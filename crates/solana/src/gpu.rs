//! GPU engine (OpenCL).
//!
//! Seeds come from ChaCha20 under a fresh secret 256-bit key per run (OS CSPRNG), one seed per index, so every
//! key is independent and unpredictable without that key (which never leaves this process). The GPU derives
//! each public key (SHA-512, clamp, fixed-base multiply with a 32 x 256 precomputed table, one shared inversion
//! per thread) and reports only the index of a match. The host regenerates that seed and re-derives the address
//! with ed25519-dalek before it becomes a result.

use crate::verify;
use addrgen_core::b58pat::Base58Pattern;
use addrgen_core::chacha;
use addrgen_core::{Ctl, Run};
use addrgen_gpu::Gpu;
use curve25519_dalek::constants::ED25519_BASEPOINT_POINT;
use curve25519_dalek::edwards::EdwardsPoint;
use curve25519_dalek::traits::Identity;
use num_bigint::BigUint;
use ocl::{Buffer, Kernel, MemFlags};
use std::sync::{mpsc, OnceLock};
use std::time::Duration;

pub const MAX_FOUND: usize = 64;
/// Keys per GPU thread per launch (they share one field inversion).
pub const KPT: usize = 16;
const MAX_INTERVALS: usize = 512;

fn p() -> BigUint {
    (BigUint::from(1u8) << 255u32) - BigUint::from(19u8)
}

/// Inverse via Fermat (p is prime).
fn inv(a: &BigUint, p: &BigUint) -> BigUint {
    a.modpow(&(p - BigUint::from(2u8)), p)
}

/// x from a compressed Edwards point (y + sign bit).
fn recover_x(bytes: &[u8; 32], p: &BigUint, d: &BigUint, sqrt_m1: &BigUint) -> (BigUint, BigUint) {
    let mut yb = *bytes;
    let sign = yb[31] >> 7;
    yb[31] &= 0x7f;
    let y = BigUint::from_bytes_le(&yb);
    let one = BigUint::from(1u8);
    let y2 = &y * &y % p;
    let u = (&y2 + p - &one) % p;
    let v = (d * &y2 + &one) % p;
    let v3 = &v * &v % p * &v % p;
    let v7 = &v3 * &v3 % p * &v % p;
    let e = (p - BigUint::from(5u8)) >> 3u32;
    let mut x = &u * &v3 % p * (&u * &v7 % p).modpow(&e, p) % p;
    if &v * &x % p * &x % p != u {
        x = x * sqrt_m1 % p;
    }
    if (x.bit(0) as u8) != sign {
        x = (p - &x) % p;
    }
    (x, y)
}

fn limbs(v: &BigUint) -> [u32; 8] {
    let d = v.to_u32_digits();
    std::array::from_fn(|i| d.get(i).copied().unwrap_or(0))
}

/// table[i][j] = j * 256^i * B as (y+x, y-x, 2dxy), 24 limbs per entry. Built once (~0.3 s).
fn table() -> &'static Vec<u32> {
    static T: OnceLock<Vec<u32>> = OnceLock::new();
    T.get_or_init(|| {
        let p = p();
        let d = (&p - BigUint::from(121665u32)) * inv(&BigUint::from(121666u32), &p) % &p;
        let sqrt_m1 = BigUint::from(2u8).modpow(&((&p - BigUint::from(1u8)) >> 2u32), &p);
        let mut bases = vec![ED25519_BASEPOINT_POINT];
        for _ in 1..32 {
            let mut b = *bases.last().unwrap();
            for _ in 0..8 {
                b = b + b;
            }
            bases.push(b);
        }
        let rows: Vec<Vec<u32>> = std::thread::scope(|s| {
            let hs: Vec<_> = bases
                .iter()
                .map(|base| {
                    let (p, d, sqrt_m1) = (&p, &d, &sqrt_m1);
                    s.spawn(move || {
                        let mut row = Vec::with_capacity(256 * 24);
                        let mut acc = EdwardsPoint::identity();
                        for _ in 0..256 {
                            let (x, y) = recover_x(&acc.compress().to_bytes(), p, d, sqrt_m1);
                            let ypx = (&y + &x) % p;
                            let ymx = (&y + p - &x) % p;
                            let xy2d = BigUint::from(2u8) * d % p * &x % p * &y % p;
                            for v in [ypx, ymx, xy2d] {
                                row.extend_from_slice(&limbs(&v));
                            }
                            acc += base;
                        }
                        row
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        rows.concat()
    })
}

/// SHA-512 round constants: the first 64 bits of the fractional parts of the cube roots of the first 80 primes.
fn sha512_k() -> Vec<u64> {
    let mut primes = Vec::new();
    let mut n = 2u64;
    while primes.len() < 80 {
        if (2..n).take_while(|d| d * d <= n).all(|d| n % d != 0) {
            primes.push(n);
        }
        n += 1;
    }
    primes
        .iter()
        .map(|&p| {
            let r = (BigUint::from(p) << 192u32).cbrt();
            let digits = (r % (BigUint::from(1u8) << 64u32)).to_u64_digits();
            digits.first().copied().unwrap_or(0)
        })
        .collect()
}

/// Big-endian number ranges [lo, hi) of 32-byte keys whose base58 form starts with the prefix, as 16 words each.
fn prefix_intervals(pat: &Base58Pattern) -> Result<Vec<[u32; 16]>, String> {
    if pat.prefix_masks.is_empty() {
        return Ok(Vec::new());
    }
    // Base58 writes each leading zero byte as '1', then the rest of the number. So k leading '1's mean
    // "first k bytes are zero and byte k is not"; the remaining prefix applies to the number itself.
    let k = pat.prefix_masks.iter().take_while(|&&m| m == 1).count();
    if k >= 32 {
        return Err("Too many leading 1s".into());
    }
    let rest = &pat.prefix_masks[k..];
    let one = BigUint::from(1u8);
    let max = (&one << 256u32) - &one;
    let zone_lo = &one << (8 * (31 - k) as u32);
    let zone_hi = (&one << (8 * (32 - k) as u32)).min(max.clone());
    let mut iv: Vec<(BigUint, BigUint)> = Vec::new();
    if rest.is_empty() {
        // Only 1s: the first k bytes are zero, anything after (more zeros give more 1s, still a match).
        iv.push((BigUint::from(0u8), zone_hi));
    } else {
        let m = rest.len() as u32;
        let mut variants: Vec<BigUint> = vec![BigUint::from(0u8)];
        for &mask in rest {
            let digits: Vec<u32> = (0..58).filter(|d| mask >> d & 1 == 1).collect();
            variants = variants.iter().flat_map(|v| digits.iter().map(move |&d| v * 58u32 + d)).collect();
            if variants.len() > MAX_INTERVALS {
                return Err("Too many letter-case combinations in the prefix for the GPU; shorten it or match exact case".into());
            }
        }
        let b58 = BigUint::from(58u8);
        for len in m..=44 {
            let len_lo = b58.pow(len - 1).max(zone_lo.clone());
            let len_hi = b58.pow(len).min(zone_hi.clone());
            if len_lo >= len_hi {
                continue;
            }
            let scale = b58.pow(len - m);
            for v in &variants {
                let lo = (v * &scale).max(len_lo.clone());
                let hi = ((v + 1u32) * &scale).min(len_hi.clone());
                if lo < hi {
                    iv.push((lo, hi));
                }
            }
        }
    }
    iv.sort();
    let mut merged: Vec<(BigUint, BigUint)> = Vec::new();
    for (lo, hi) in iv {
        match merged.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.clone().max(hi),
            _ => merged.push((lo, hi)),
        }
    }
    if merged.len() > MAX_INTERVALS {
        return Err("Prefix too complex for the GPU".into());
    }
    let words = |v: &BigUint| -> [u32; 8] {
        let l = limbs(v);
        std::array::from_fn(|i| l[7 - i])
    };
    Ok(merged
        .iter()
        .map(|(lo, hi)| {
            let mut w = [0u32; 16];
            w[..8].copy_from_slice(&words(lo));
            w[8..].copy_from_slice(&words(hi));
            w
        })
        .collect())
}

pub fn source(pat: &Base58Pattern) -> Result<String, String> {
    let suf_n = pat.suffix_masks.len();
    if suf_n > 9 {
        return Err("The GPU handles suffixes up to 9 characters (longer would take millions of years anyway)".into());
    }
    let iv = prefix_intervals(pat)?;
    let mut s = format!("#define KPT {KPT}\n#define MAX_FOUND {MAX_FOUND}\n#define SUF_N {suf_n}\n#define SUF_MOD {}UL\n#define PRE_N {}\n", 58u64.pow(suf_n as u32), iv.len());
    let masks: Vec<String> = pat.suffix_masks.iter().map(|m| format!("0x{m:x}UL")).collect();
    s += &format!("__constant ulong SUF_MASKS[{}] = {{{}}};\n", suf_n.max(1), if masks.is_empty() { "0".into() } else { masks.join(",") });
    let ivw: Vec<String> = iv.iter().flatten().map(|w| format!("0x{w:08x}u")).collect();
    s += &format!("__constant uint PRE_IV[{}] = {{{}}};\n", (iv.len() * 16).max(1), if ivw.is_empty() { "0".into() } else { ivw.join(",") });
    s += &format!("__constant ulong SHA512_K[80] = {{{}}};\n", sha512_k().iter().map(|k| format!("0x{k:016x}UL")).collect::<Vec<_>>().join(","));
    s += chacha::CHACHA_CL;
    s += include_str!("ed25519.cl");
    Ok(s)
}

pub fn start(pattern: Base58Pattern, index: usize, max_hits: Option<u64>) -> Result<Run, String> {
    let src = source(&pattern)?;
    let name = addrgen_gpu::list_devices().into_iter().find(|g| g.index == index).map(|g| g.name.trim().to_string()).unwrap_or_default();
    let (mut run, ctl) = Run::new(format!("GPU #{index} {name}"), max_hits);
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
    run.add_worker(std::thread::spawn(move || {
        if let Err(e) = worker(&pattern, &src, index, &ctl, &ready_tx) {
            let _ = ready_tx.send(Err(e.clone()));
            ctl.fail(e);
        }
    }));
    match ready_rx.recv() {
        Ok(Ok(())) => Ok(run),
        Ok(Err(e)) => Err(e),
        Err(_) => Err(run.error().unwrap_or_else(|| "GPU worker exited".into())),
    }
}

fn worker(pattern: &Base58Pattern, src: &str, index: usize, ctl: &Ctl, ready: &mpsc::Sender<Result<(), String>>) -> Result<(), String> {
    let gpu = Gpu::open(index, src, &[])?;
    let e = |e: ocl::Error| e.to_string();
    let q = gpu.queue.clone();
    let mut threads = gpu.info.compute_units as usize * 1024;
    let key = addrgen_core::random32();
    let ck = Buffer::<u32>::builder().queue(q.clone()).flags(MemFlags::READ_ONLY).len(8).copy_host_slice(&chacha::key_words(&key)).build().map_err(e)?;
    let tab = table();
    let table = Buffer::<u32>::builder().queue(q.clone()).flags(MemFlags::READ_ONLY).len(tab.len()).copy_host_slice(tab).build().map_err(e)?;
    let max_threads = threads * 8;
    let scratch = Buffer::<u32>::builder().queue(q.clone()).len(KPT * 32 * max_threads).build().map_err(e)?;
    let count = Buffer::<u32>::builder().queue(q.clone()).len(1).fill_val(0u32).build().map_err(e)?;
    let found = Buffer::<u64>::builder().queue(q.clone()).len(MAX_FOUND).build().map_err(e)?;
    let kernel = Kernel::builder()
        .program(&gpu.program)
        .name("sol_step")
        .queue(q.clone())
        .global_work_size(threads)
        .arg(&ck)
        .arg(0u64)
        .arg(&table)
        .arg(&scratch)
        .arg(&count)
        .arg(&found)
        .build()
        .map_err(e)?;
    let _ = ready.send(Ok(()));

    let mut base = 0u64;
    let mut n = [0u32; 1];
    let mut hits = vec![0u64; MAX_FOUND];
    while !ctl.stopped() {
        kernel.set_arg(1, base).map_err(e)?;
        let t = std::time::Instant::now();
        unsafe { kernel.cmd().global_work_size(threads).enq().map_err(e)? };
        count.read(&mut n[..]).enq().map_err(e)?;
        let took = t.elapsed();
        if n[0] > 0 {
            found.read(&mut hits[..]).enq().map_err(e)?;
            count.write(&[0u32][..]).enq().map_err(e)?;
            for &idx in &hits[..(n[0] as usize).min(MAX_FOUND)] {
                if let Some(hit) = verify(pattern, &chacha::seed(&key, idx)) {
                    if !ctl.emit(hit) {
                        return Ok(());
                    }
                }
            }
        }
        let done = (threads * KPT) as u64;
        ctl.add_attempts(done);
        base += done;
        // Grow the launch until it takes ~60 ms (bigger launches keep the GPU busier).
        if took < Duration::from_millis(30) && threads * 2 <= max_threads {
            threads *= 2;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes the generated OpenCL sources to $ADDRGEN_DUMP_CL so other compilers can check them
    /// (e.g. clang for AMD: `clang -x cl -cl-std=CL1.2 -target amdgcn-amd-amdhsa -mcpu=gfx1103 -c`).
    #[test]
    #[ignore]
    fn dump_kernel_sources() {
        let dir = std::path::PathBuf::from(std::env::var("ADDRGEN_DUMP_CL").expect("set ADDRGEN_DUMP_CL to a folder"));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, pre, suf, ic) in [("sol_suffix", "", "pump", false), ("sol_prefix_suffix_anycase", "Ab", "pump", true), ("sol_prefix_ones", "11A", "", false)] {
            let pat = Base58Pattern::new(pre, suf, ic).unwrap();
            std::fs::write(dir.join(format!("{name}.cl")), source(&pat).unwrap()).unwrap();
        }
    }

    #[test]
    fn sha512_constants() {
        let k = sha512_k();
        assert_eq!(k[0], 0x428a2f98d728ae22);
        assert_eq!(k[79], 0x6c44198c4a475817);
    }

    #[test]
    fn table_matches_dalek() {
        let t = table();
        // Entry [1][3] = 3 * 256 * B: check y from (y+x)+(y-x) = 2y.
        let p = p();
        let e = &t[(256 + 3) * 24..(256 + 4) * 24];
        let big = |w: &[u32]| BigUint::from_slice(w);
        let two_y = (big(&e[..8]) + big(&e[8..16])) % &p;
        let pt = ED25519_BASEPOINT_POINT * curve25519_dalek::Scalar::from(768u32);
        let mut yb = pt.compress().to_bytes();
        yb[31] &= 0x7f;
        assert_eq!(two_y, BigUint::from_bytes_le(&yb) * 2u32 % &p);
    }

    #[test]
    fn prefix_intervals_cover_exactly() {
        use rand::RngCore;
        let mut rng = rand::thread_rng();
        for (pre, ic) in [("A", false), ("Bo", true), ("zz", false), ("9", false), ("1", false), ("11", false), ("1A", false), ("1z", true), ("2", false)] {
            let pat = Base58Pattern::new(pre, "", ic).unwrap();
            let iv = prefix_intervals(&pat).unwrap();
            for _ in 0..30000 {
                let mut pk = [0u8; 32];
                rng.fill_bytes(&mut pk);
                // Include keys with 0-2 leading zero bytes (those encode with leading '1's).
                let zeros = (rng.next_u32() % 3) as usize;
                pk[..zeros].fill(0);
                let n: Vec<u32> = (0..8).map(|i| u32::from_be_bytes(pk[i * 4..i * 4 + 4].try_into().unwrap())).collect();
                let inside = iv.iter().any(|w| n.as_slice() >= &w[..8] && n.as_slice() < &w[8..]);
                assert_eq!(inside, pat.matches(&pk), "{pre} {}", bs58::encode(pk).into_string());
            }
        }
    }

    fn gpu() -> Option<usize> {
        addrgen_gpu::test_device().map(|g| g.index)
    }

    #[test]
    fn gpu_public_keys_match_dalek() {
        let Some(index) = gpu() else { return };
        let pat = Base58Pattern::new("", "z", false).unwrap();
        let g = Gpu::open(index, &source(&pat).unwrap(), &[]).unwrap();
        let key = addrgen_core::random32();
        let q = g.queue.clone();
        let n = 256;
        let ck = Buffer::<u32>::builder().queue(q.clone()).len(8).copy_host_slice(&chacha::key_words(&key)).build().unwrap();
        let tab = Buffer::<u32>::builder().queue(q.clone()).len(table().len()).copy_host_slice(table()).build().unwrap();
        let out = Buffer::<u32>::builder().queue(q.clone()).len(n * 8).build().unwrap();
        let k = Kernel::builder().program(&g.program).name("sol_pub").queue(q.clone()).global_work_size(n).arg(&ck).arg(1000u64).arg(&tab).arg(&out).build().unwrap();
        unsafe { k.enq().unwrap() };
        let mut v = vec![0u32; n * 8];
        out.read(&mut v).enq().unwrap();
        for i in 0..n {
            let got: Vec<u8> = v[i * 8..i * 8 + 8].iter().flat_map(|w| w.to_le_bytes()).collect();
            let want = crate::public_key(&chacha::seed(&key, 1000 + i as u64));
            assert_eq!(hex::encode(&got), hex::encode(want), "index {i}");
        }
    }


    #[test]
    fn gpu_stages_match_cpu() {
        use sha2::Digest;
        let Some(index) = gpu() else { return };
        let pat = Base58Pattern::new("", "z", false).unwrap();
        let extra = r#"
__kernel void sol_dbg(__constant uint *ck, __global uint *out) {
    uint gid = get_global_id(0);
    uint seed[8]; ulong dg[4];
    addrgen_seed(ck, 1000 + gid, seed);
    sha512_32(seed, dg);
    __global uint *o = out + gid * 40;
    for (int w = 0; w < 8; w++) o[w] = seed[w];
    for (int w = 0; w < 4; w++) { o[8 + 2*w] = (uint)dg[w]; o[9 + 2*w] = (uint)(dg[w] >> 32); }
    uint a[8], b[8], r[8];
    for (int w = 0; w < 8; w++) { a[w] = seed[w]; b[w] = (uint)(dg[w>>1] >> (32*(w&1))); }
    fe_mul(r, a, b); for (int w = 0; w < 8; w++) o[16 + w] = r[w];
    fe_add(r, a, b); for (int w = 0; w < 8; w++) o[24 + w] = r[w];
    fe_sub(r, a, b); for (int w = 0; w < 8; w++) o[32 + w] = r[w];
}
"#;
        let src = format!("{}{}", source(&pat).unwrap(), extra);
        let g = Gpu::open(index, &src, &[]).unwrap();
        let key = addrgen_core::random32();
        let q = g.queue.clone();
        let n = 64;
        let ck = Buffer::<u32>::builder().queue(q.clone()).len(8).copy_host_slice(&chacha::key_words(&key)).build().unwrap();
        let out = Buffer::<u32>::builder().queue(q.clone()).len(n * 40).build().unwrap();
        let k = Kernel::builder().program(&g.program).name("sol_dbg").queue(q.clone()).global_work_size(n).arg(&ck).arg(&out).build().unwrap();
        unsafe { k.enq().unwrap() };
        let mut v = vec![0u32; n * 40];
        out.read(&mut v).enq().unwrap();
        let p = (BigUint::from(1u8) << 255u32) - 19u32;
        let big = |w: &[u32]| BigUint::from_slice(w);
        let mut bad = [0usize; 5];
        for i in 0..n {
            let o = &v[i * 40..i * 40 + 40];
            let seed = chacha::seed(&key, 1000 + i as u64);
            let sw: Vec<u32> = seed.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            if o[..8] != sw[..] { bad[0] += 1; }
            let h = sha2::Sha512::digest(seed);
            let dw: Vec<u32> = (0..4).flat_map(|w| { let x = u64::from_be_bytes(h[w*8..w*8+8].try_into().unwrap()); [x as u32, (x >> 32) as u32] }).collect();
            if o[8..16] != dw[..] { bad[1] += 1; }
            let (a, b) = (big(&sw), big(&dw));
            if big(&o[16..24]) % &p != (&a * &b) % &p { bad[2] += 1; }
            if big(&o[24..32]) % &p != (&a + &b) % &p { bad[3] += 1; }
            if big(&o[32..40]) % &p != (&a + &p * 4u32 - &b) % &p { bad[4] += 1; }
        }
        assert_eq!(bad, [0; 5], "mismatches: seed, sha512, mul, add, sub");
    }

    #[test]
    fn gpu_finds_verified_keys() {
        let Some(index) = gpu() else { return };
        for (p, s, ic) in [("", "ab", false), ("C", "", false), ("Ab", "x", true), ("1", "", false), ("1A", "", false)] {
            let pat = Base58Pattern::new(p, s, ic).unwrap();
            let run = start(pat, index, Some(3)).unwrap();
            let hits = run.collect(3);
            assert_eq!(hits.len(), 3, "{p}…{s} {:?}", run.error());
        }
    }
}
