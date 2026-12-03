//! GPU engines (OpenCL). The GPU only reports candidate indices; the host rebuilds each candidate and checks it
//! with the independent CPU code (`verify_key` / `verify_salt`) before it becomes a result.

use crate::hash::Create2Block;
use crate::{salt_base, verify_salt, Job, Mode};
use addrgen_core::hexpat::HexPattern;
use addrgen_core::{Ctl, Run};
use addrgen_gpu::Gpu;
use ocl::{Buffer, Kernel, MemFlags};
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub const MAX_FOUND: usize = 64;
/// Aim for kernel launches of about this long (keeps the desktop responsive and stop quick).
const TARGET_LAUNCH: Duration = Duration::from_millis(60);

/// Address match as (mask, value) on hash lanes 1..=3 (address = hash bytes 12..32, lanes are little-endian).
/// Digits only; the exact EIP-55 case is checked on the host.
pub fn lane_masks(p: &HexPattern) -> [(u64, u64); 3] {
    let mut out = [(0u64, 0u64); 3];
    let mut set = |nib: usize, val: u8| {
        let byte = 12 + nib / 2;
        let (lane, pos) = (byte / 8, byte % 8);
        let shift = 8 * pos + if nib % 2 == 0 { 4 } else { 0 };
        out[lane - 1].0 |= 0xf << shift;
        out[lane - 1].1 |= (val as u64) << shift;
    };
    for (i, &v) in p.prefix.iter().enumerate() {
        set(i, v);
    }
    let start = 40 - p.suffix.len();
    for (i, &v) in p.suffix.iter().enumerate() {
        set(start + i, v);
    }
    out
}

pub fn start(job: Job, index: usize, max_hits: Option<u64>) -> Result<Run, String> {
    let name = addrgen_gpu::list_devices().into_iter().find(|g| g.index == index).map(|g| g.name.trim().to_string()).unwrap_or_default();
    let (mut run, ctl) = Run::new(format!("GPU #{index} {name}"), max_hits);
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
    run.add_worker(std::thread::spawn(move || {
        let res = match &job.mode {
            Mode::Create2 { .. } => create2(&job, index, &ctl, &ready_tx),
            _ => crate::gpu_keys::run(&job, index, &ctl, &ready_tx),
        };
        if let Err(e) = res {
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

pub(crate) fn create2_source() -> String {
    format!(
        "{}\n#define MAX_FOUND {MAX_FOUND}\n{}",
        addrgen_gpu::keccak_cl(),
        r#"
__kernel void create2(__constant ulong *base, ulong start, uint iters,
                      ulong m1, ulong v1, ulong m2, ulong v2, ulong m3, ulong v3,
                      __global uint *count, __global ulong *found) {
    ulong c0 = start + (ulong)get_global_id(0) * iters;
    for (uint it = 0; it < iters; it++) {
        ulong c = c0 + it;
        ulong a0 = base[0], a1 = base[1], a2 = base[2], a3 = base[3], a4 = base[4], a5 = base[5], a6 = base[6],
              a7 = base[7], a8 = base[8], a9 = base[9], a10 = base[10], a11 = base[11], a12 = base[12], a13 = base[13],
              a14 = base[14], a15 = base[15], a16 = base[16], a17 = 0, a18 = 0, a19 = 0, a20 = 0, a21 = 0, a22 = 0,
              a23 = 0, a24 = 0;
        // Salt bytes 24..32 (block bytes 45..53) = counter, big-endian.
        a5 |= ((c >> 56) & 0xff) << 40 | ((c >> 48) & 0xff) << 48 | ((c >> 40) & 0xff) << 56;
        a6 |= ((c >> 32) & 0xff) | ((c >> 24) & 0xff) << 8 | ((c >> 16) & 0xff) << 16 | ((c >> 8) & 0xff) << 24 | (c & 0xff) << 32;
        KECCAK_F_UNROLLED
        if ((a1 & m1) == v1 && (a2 & m2) == v2 && (a3 & m3) == v3) {
            uint i = atomic_inc(count);
            if (i < MAX_FOUND) found[i] = c;
        }
    }
}
"#
    )
}

fn create2(job: &Job, index: usize, ctl: &Ctl, ready: &mpsc::Sender<Result<(), String>>) -> Result<(), String> {
    let Mode::Create2 { deployer, init_hash, salt_prefix } = &job.mode else { unreachable!() };
    let gpu = Gpu::open(index, &create2_source(), &[])?;
    let e = |e: ocl::Error| e.to_string();
    let q = gpu.queue.clone();
    let global = gpu.info.compute_units as usize * 4096;
    let base = Buffer::<u64>::builder().queue(q.clone()).flags(MemFlags::READ_ONLY).len(17).build().map_err(e)?;
    let count = Buffer::<u32>::builder().queue(q.clone()).len(1).fill_val(0u32).build().map_err(e)?;
    let found = Buffer::<u64>::builder().queue(q.clone()).len(MAX_FOUND).build().map_err(e)?;
    let m = lane_masks(&job.pattern);
    let kernel = Kernel::builder()
        .program(&gpu.program)
        .name("create2")
        .queue(q.clone())
        .global_work_size(global)
        .arg(&base)
        .arg(0u64)
        .arg(1u32)
        .arg(m[0].0)
        .arg(m[0].1)
        .arg(m[1].0)
        .arg(m[1].1)
        .arg(m[2].0)
        .arg(m[2].1)
        .arg(&count)
        .arg(&found)
        .build()
        .map_err(e)?;
    let _ = ready.send(Ok(()));

    let mut iters: u32 = 16;
    let mut n = [0u32; 1];
    let mut hits = vec![0u64; MAX_FOUND];
    while !ctl.stopped() {
        // Fresh random salt for each span of 2^40 tries.
        let mut blk = Create2Block::new(deployer, &salt_base(salt_prefix), init_hash);
        base.write(&blk.lanes()[..]).enq().map_err(e)?;
        let mut start = 0u64;
        while !ctl.stopped() && start < (1u64 << 40) {
            let per = global as u64 * iters as u64;
            kernel.set_arg(1, start).map_err(e)?;
            kernel.set_arg(2, iters).map_err(e)?;
            let t = Instant::now();
            unsafe { kernel.enq().map_err(e)? };
            count.read(&mut n[..]).enq().map_err(e)?;
            let took = t.elapsed();
            if n[0] > 0 {
                found.read(&mut hits[..]).enq().map_err(e)?;
                count.write(&[0u32][..]).enq().map_err(e)?;
                for &c in &hits[..(n[0] as usize).min(MAX_FOUND)] {
                    blk.address(c); // sets the counter bytes in the salt
                    if let Some(hit) = verify_salt(job, &blk.salt()) {
                        if !ctl.emit(hit) {
                            return Ok(());
                        }
                    }
                }
            }
            ctl.add_attempts(per);
            start += per;
            iters = tune(iters, took);
        }
    }
    Ok(())
}

/// Adjust work per launch toward TARGET_LAUNCH.
pub(crate) fn tune(iters: u32, took: Duration) -> u32 {
    if took < TARGET_LAUNCH / 2 && iters < 1 << 16 {
        iters * 2
    } else if took > TARGET_LAUNCH * 2 && iters > 1 {
        iters / 2
    } else {
        iters
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash;

    #[test]
    fn lane_masks_select_the_right_nibbles() {
        use rand::RngCore;
        let mut rng = rand::thread_rng();
        for (p, s) in [("ab", ""), ("", "cd"), ("1234567", "89"), ("", "f"), ("0", "")] {
            let pat = HexPattern::new(p, s, false).unwrap();
            let m = lane_masks(&pat);
            for i in 0..20000 {
                let mut h = [0u8; 32];
                rng.fill_bytes(&mut h);
                if i % 2 == 0 {
                    // force some matches
                    let a = hex::encode(&h[12..]);
                    let forced = format!("{p}{}{s}", &a[p.len()..40 - s.len()]);
                    h[12..].copy_from_slice(&hex::decode(forced).unwrap());
                }
                let lanes: Vec<u64> = (0..4).map(|l| u64::from_le_bytes(h[l * 8..l * 8 + 8].try_into().unwrap())).collect();
                let gpu = (1..4).all(|l| lanes[l] & m[l - 1].0 == m[l - 1].1);
                let addr: [u8; 20] = h[12..].try_into().unwrap();
                assert_eq!(gpu, pat.matches_digits(&addr));
            }
        }
    }

    /// Writes the generated OpenCL sources to $ADDRGEN_DUMP_CL so other compilers can check them.
    #[test]
    #[ignore]
    fn dump_kernel_sources() {
        let dir = std::path::PathBuf::from(std::env::var("ADDRGEN_DUMP_CL").expect("set ADDRGEN_DUMP_CL to a folder"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("evm_create2.cl"), create2_source()).unwrap();
        std::fs::write(dir.join("evm_wallet.cl"), crate::gpu_keys::source(false)).unwrap();
        std::fs::write(dir.join("evm_create.cl"), crate::gpu_keys::source(true)).unwrap();
    }

    #[test]
    fn gpu_create2_finds_verified_salts() {
        let Some(g) = addrgen_gpu::test_device() else {
            eprintln!("no GPU, skipped");
            return;
        };
        let pat = HexPattern::new("abc", "d", false).unwrap();
        let job = Job::new(Mode::Create2 { deployer: [0x42; 20], init_hash: [7; 32], salt_prefix: vec![0xaa; 4] }, pat).unwrap();
        let run = start(job, g.index, Some(5)).unwrap();
        let hits = run.collect(5);
        assert_eq!(hits.len(), 5, "{:?}", run.error());
        for h in hits {
            let salt: [u8; 32] = hex::decode(&h.get("Salt").unwrap()[2..]).unwrap().try_into().unwrap();
            let a = hash::create2_address(&[0x42; 20], &salt, &[7; 32]);
            assert!(hex::encode(a).starts_with("abc") && hex::encode(a).ends_with('d'));
            assert_eq!(&salt[..4], &[0xaa; 4]);
        }
    }
}
