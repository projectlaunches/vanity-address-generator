//! GPU wallet / CREATE engine.
//!
//! Each GPU thread owns a secret random starting key k_t (OS CSPRNG, made on the host) and its point k_t·G.
//! A launch checks the keys centre-H ..= centre+H with one shared inversion, then moves the centre by 2H+1.
//! A candidate comes back as (thread, offset); the host rebuilds the key from k_t, checks it with the plain
//! CPU derivation, and gives that thread a brand-new random key so later results are never related to it.

use crate::gpu::{lane_masks, tune, MAX_FOUND};
use crate::{hash, verify_key, Job, Mode};
use addrgen_core::Ctl;
use addrgen_gpu::Gpu;
use k256::elliptic_curve::group::Curve;
use k256::elliptic_curve::rand_core::OsRng;
use k256::elliptic_curve::sec1::ToEncodedPoint;
use k256::elliptic_curve::PrimeField;
use k256::{AffinePoint, NonZeroScalar, ProjectivePoint, Scalar};
use ocl::{Buffer, Kernel, MemFlags};
use std::collections::HashSet;
use std::sync::mpsc;

/// Points on each side of the centre per thread per launch.
pub const H: usize = 128;
const SPAN: u64 = 2 * H as u64 + 1;

pub fn source(create: bool) -> String {
    format!(
        "#define H {H}\n#define MAX_FOUND {MAX_FOUND}\n#define CREATE {}\n{}\n{}",
        create as u32,
        addrgen_gpu::keccak_cl(),
        include_str!("secp256k1.cl")
    )
}

/// 8 little-endian u32 limbs from a 32-byte big-endian value.
pub(crate) fn limbs(be: &[u8]) -> [u32; 8] {
    std::array::from_fn(|w| u32::from_be_bytes(be[28 - 4 * w..32 - 4 * w].try_into().unwrap()))
}

fn point_limbs(p: &AffinePoint) -> ([u32; 8], [u32; 8]) {
    let e = p.to_encoded_point(false);
    let b = e.as_bytes();
    (limbs(&b[1..33]), limbs(&b[33..65]))
}

/// i·G for i = 1..=H, then (2H+1)·G; 16 limbs each (x then y).
fn g_table() -> Vec<u32> {
    let mut proj: Vec<ProjectivePoint> = (1..=H as u64).map(|i| ProjectivePoint::GENERATOR * Scalar::from(i)).collect();
    proj.push(ProjectivePoint::GENERATOR * Scalar::from(SPAN));
    let mut aff = vec![AffinePoint::IDENTITY; proj.len()];
    ProjectivePoint::batch_normalize(&proj, &mut aff);
    let mut out = Vec::with_capacity(aff.len() * 16);
    for a in &aff {
        let (x, y) = point_limbs(a);
        out.extend_from_slice(&x);
        out.extend_from_slice(&y);
    }
    out
}

/// Constant RLP lanes (0, 2, 3) for CREATE: the block with an all-zero address.
fn create_lanes(nonce: u64) -> (u64, u64, u64) {
    let rlp = hash::rlp_create(&[0u8; 20], nonce);
    let mut b = [0u8; 32];
    b[..rlp.len()].copy_from_slice(&rlp);
    b[rlp.len()] = 0x01;
    let lane = |i: usize| u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
    (lane(0), lane(2), lane(3))
}

/// Fresh random keys and their points for `n` threads, using all CPU cores.
fn fresh_keys(n: usize) -> (Vec<Scalar>, Vec<AffinePoint>) {
    let threads = addrgen_core::cpu_threads().max(1);
    let chunk = n.div_ceil(threads);
    let parts: Vec<(Vec<Scalar>, Vec<AffinePoint>)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|i| {
                let len = chunk.min(n.saturating_sub(i * chunk));
                s.spawn(move || {
                    let keys: Vec<Scalar> = (0..len).map(|_| *NonZeroScalar::random(&mut OsRng)).collect();
                    let proj: Vec<ProjectivePoint> = keys.iter().map(|k| ProjectivePoint::GENERATOR * k).collect();
                    let mut aff = vec![AffinePoint::IDENTITY; len];
                    ProjectivePoint::batch_normalize(&proj, &mut aff);
                    (keys, aff)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    parts.into_iter().fold((Vec::with_capacity(n), Vec::with_capacity(n)), |(mut k, mut p), (a, b)| {
        k.extend(a);
        p.extend(b);
        (k, p)
    })
}

pub fn run(job: &Job, index: usize, ctl: &Ctl, ready: &mpsc::Sender<Result<(), String>>) -> Result<(), String> {
    let nonce = match job.mode {
        Mode::Create { nonce } => Some(nonce),
        _ => None,
    };
    let gpu = Gpu::open(index, &source(nonce.is_some()), &[])?;
    let e = |e: ocl::Error| e.to_string();
    let q = gpu.queue.clone();
    let threads = gpu.info.compute_units as usize * 1024;

    let (mut keys, points) = fresh_keys(threads);
    let mut cen_host = vec![0u32; 16 * threads];
    for (t, p) in points.iter().enumerate() {
        let (x, y) = point_limbs(p);
        for w in 0..8 {
            cen_host[w * threads + t] = x[w];
            cen_host[(8 + w) * threads + t] = y[w];
        }
    }
    let cen = Buffer::<u32>::builder().queue(q.clone()).len(cen_host.len()).copy_host_slice(&cen_host).build().map_err(e)?;
    drop(cen_host);
    let pre = Buffer::<u32>::builder().queue(q.clone()).len(H * 8 * threads).build().map_err(e)?;
    let gt_host = g_table();
    let gt = Buffer::<u32>::builder().queue(q.clone()).flags(MemFlags::READ_ONLY).len(gt_host.len()).copy_host_slice(&gt_host).build().map_err(e)?;
    let count = Buffer::<u32>::builder().queue(q.clone()).len(1).fill_val(0u32).build().map_err(e)?;
    let found = Buffer::<u64>::builder().queue(q.clone()).len(MAX_FOUND).build().map_err(e)?;
    let m = lane_masks(&job.pattern);
    let (t0, t2, t3) = create_lanes(nonce.unwrap_or(0));
    let kernel = Kernel::builder()
        .program(&gpu.program)
        .name("evm_step")
        .queue(q.clone())
        .global_work_size(threads)
        .arg(&cen)
        .arg(&pre)
        .arg(&gt)
        .arg(m[0].0)
        .arg(m[0].1)
        .arg(m[1].0)
        .arg(m[1].1)
        .arg(m[2].0)
        .arg(m[2].1)
        .arg(t0)
        .arg(t2)
        .arg(t3)
        .arg(&count)
        .arg(&found)
        .build()
        .map_err(e)?;
    let _ = ready.send(Ok(()));

    // Key of thread t at launch `round`, offset `off`: keys[t] + (round - since[t]) * SPAN + off.
    let mut since = vec![0u64; threads];
    let mut round = 0u64;
    let mut n = [0u32; 1];
    let mut hits = vec![0u64; MAX_FOUND];
    let _ = tune; // launches are fixed-size here (one batch per thread)
    while !ctl.stopped() {
        unsafe { kernel.enq().map_err(e)? };
        count.read(&mut n[..]).enq().map_err(e)?;
        if n[0] > 0 {
            found.read(&mut hits[..]).enq().map_err(e)?;
            count.write(&[0u32][..]).enq().map_err(e)?;
            let mut reseeded = HashSet::new();
            for &f in &hits[..(n[0] as usize).min(MAX_FOUND)] {
                let t = (f >> 32) as usize;
                if t >= threads || !reseeded.insert(t) {
                    continue; // a second candidate from the same thread would be related to the first
                }
                let off = (f & 0xffff_ffff) as i64 - 0x10000;
                let base = keys[t] + Scalar::from((round - since[t]) * SPAN);
                let key = if off >= 0 { base + Scalar::from(off as u64) } else { base - Scalar::from(off.unsigned_abs()) };
                let key_bytes: [u8; 32] = key.to_repr().into();
                let hit = verify_key(job, &key_bytes);
                // New random key for this thread either way.
                let k = *NonZeroScalar::random(&mut OsRng);
                let (x, y) = point_limbs(&(ProjectivePoint::GENERATOR * k).to_affine());
                for w in 0..8 {
                    cen.write(&x[w..w + 1]).offset(w * threads + t).enq().map_err(e)?;
                    cen.write(&y[w..w + 1]).offset((8 + w) * threads + t).enq().map_err(e)?;
                }
                keys[t] = k;
                since[t] = round + 1;
                if let Some(hit) = hit {
                    if !ctl.emit(hit) {
                        return Ok(());
                    }
                }
            }
        }
        ctl.add_attempts(threads as u64 * SPAN);
        round += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use addrgen_core::hexpat::HexPattern;

    #[test]
    fn gpu_wallet_and_create() {
        let Some(g) = addrgen_gpu::test_device() else {
            eprintln!("no GPU, skipped");
            return;
        };
        for mode in [Mode::Wallet, Mode::Create { nonce: 0 }, Mode::Create { nonce: 1000 }] {
            let job = Job::new(mode.clone(), HexPattern::new("abc", "", false).unwrap()).unwrap();
            let run = crate::gpu::start(job, g.index, Some(4)).unwrap();
            let hits = run.collect(4);
            assert_eq!(hits.len(), 4, "{mode:?} {:?}", run.error());
            for h in &hits {
                assert!(h.fields[0].value.to_lowercase().starts_with("0xabc"), "{mode:?} {h:?}");
            }
        }
    }

    #[test]
    fn create_lanes_layout() {
        let (t0, t2, t3) = create_lanes(0);
        assert_eq!(t0 & 0xffff, 0x94d6);
        assert_eq!(t2 >> 48, 0x0180, "nonce 0 = 0x80, then the 0x01 pad");
        assert_eq!(t3, 0);
    }
}
