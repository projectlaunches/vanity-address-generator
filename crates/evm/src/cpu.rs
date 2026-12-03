//! CPU engines.
//!
//! Wallet / CREATE: pick a random key k (OS CSPRNG), compute P = k·G once, then check the 2·HALF+1 keys
//! k-HALF ..= k+HALF using P ± i·G from a precomputed affine table. All the additions share one field
//! inversion (Montgomery's trick), so each address costs ~6 field multiplications plus keccak, instead of
//! a full scalar multiplication. Every batch starts from a fresh random key, and after a hit the rest of
//! that batch is discarded, so no two results are related.
//!
//! CREATE2: random salt base per thread + counter, one keccak per try.

use crate::hash::{self, Create2Block, CreateHasher};
use crate::{salt_base, verify_key, verify_salt, Job, Mode};
use addrgen_core::{Ctl, Run};
use k256::elliptic_curve::group::Curve;
use k256::elliptic_curve::rand_core::OsRng;
use k256::elliptic_curve::sec1::ToEncodedPoint;
use k256::elliptic_curve::PrimeField;
use k256::{AffinePoint, FieldElement, NonZeroScalar, ProjectivePoint, Scalar};
use std::sync::{Arc, OnceLock};

/// Points on each side of the random centre per batch.
pub const HALF: usize = 512;

struct Table {
    x: Vec<FieldElement>,
    y: Vec<FieldElement>,
}

/// i·G for i = 1..=HALF, affine.
fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| {
        let mut proj = Vec::with_capacity(HALF);
        let mut p = ProjectivePoint::GENERATOR;
        for _ in 0..HALF {
            proj.push(p);
            p += ProjectivePoint::GENERATOR;
        }
        let mut aff = vec![AffinePoint::IDENTITY; HALF];
        ProjectivePoint::batch_normalize(&proj, &mut aff);
        let (x, y) = aff.iter().map(xy).unzip();
        Table { x, y }
    })
}

pub(crate) fn xy(a: &AffinePoint) -> (FieldElement, FieldElement) {
    let e = a.to_encoded_point(false);
    (FieldElement::from_bytes(e.x().unwrap()).unwrap(), FieldElement::from_bytes(e.y().unwrap()).unwrap())
}

pub fn start(job: Job, threads: usize, max_hits: Option<u64>) -> Run {
    let (mut run, ctl) = Run::new(format!("CPU ({threads} threads)"), max_hits);
    let job = Arc::new(job);
    let salts = matches!(job.mode, Mode::Create2 { .. });
    if !salts {
        table();
    }
    for _ in 0..threads {
        let (job, ctl) = (job.clone(), ctl.clone());
        run.add_worker(addrgen_core::spawn_background(move || if salts { salt_worker(&job, &ctl) } else { key_worker(&job, &ctl) }));
    }
    run
}

/// Scan one batch around a random key; returns the offset of the first matching key (if any).
/// `on_point` sees every address and returns true on a candidate.
#[inline(always)]
fn scan_batch(k: &Scalar, d: &mut [FieldElement], pre: &mut [FieldElement], mut on_point: impl FnMut(&FieldElement, &FieldElement) -> bool) -> Option<i64> {
    let t = table();
    let (px, py) = xy(&(ProjectivePoint::GENERATOR * k).to_affine());
    let mut found = None;
    if on_point(&px, &py) {
        found = Some(0);
    }
    let npx = px.negate(1);
    let npy = py.negate(1);
    let mut acc = FieldElement::ONE;
    for i in 0..HALF {
        d[i] = t.x[i] + &npx; // magnitude 3
        acc = acc * &d[i];
        pre[i] = acc;
    }
    let mut inv = Option::<FieldElement>::from(pre[HALF - 1].invert())?;
    for i in (0..HALF).rev() {
        let inv_i = if i > 0 { inv * &pre[i - 1] } else { inv };
        inv = inv * &d[i];
        let (qx, qy) = (&t.x[i], &t.y[i]);
        let nx = (px + qx).negate(2); // -(px + qx), magnitude 3
        // P + (i+1)·G
        let l = (*qy + &npy) * &inv_i;
        let x3 = l.square() + &nx;
        let y3 = l * &(px + &x3.negate(4)) + &npy;
        if on_point(&x3, &y3) && found.is_none() {
            found = Some(i as i64 + 1);
        }
        // P - (i+1)·G  (−Q = (qx, −qy))
        let l = (qy.negate(1) + &npy) * &inv_i;
        let x3 = l.square() + &nx;
        let y3 = l * &(px + &x3.negate(4)) + &npy;
        if on_point(&x3, &y3) && found.is_none() {
            found = Some(-(i as i64 + 1));
        }
    }
    found
}

fn offset_key(k: &Scalar, off: i64) -> [u8; 32] {
    let key = if off >= 0 { *k + Scalar::from(off as u64) } else { *k - Scalar::from(off.unsigned_abs()) };
    key.to_repr().into()
}

fn key_worker(job: &Job, ctl: &Ctl) {
    let mut d = vec![FieldElement::ZERO; HALF];
    let mut pre = vec![FieldElement::ZERO; HALF];
    let pat = &job.pattern;
    let mut create = match job.mode {
        Mode::Create { nonce } => Some(CreateHasher::new(nonce)),
        _ => None,
    };
    while !ctl.stopped() {
        let k: Scalar = *NonZeroScalar::random(&mut OsRng);
        let found = scan_batch(&k, &mut d, &mut pre, |x, y| {
            let a = hash::pubkey_address(&x.to_bytes(), &y.to_bytes());
            match create.as_mut() {
                Some(c) => pat.matches_digits(&c.address(&a)),
                None => pat.matches_digits(&a),
            }
        });
        ctl.add_attempts(2 * HALF as u64 + 1);
        if let Some(off) = found {
            // A digit match may still fail the exact-case check; verify_key decides (independent recompute).
            if let Some(hit) = verify_key(job, &offset_key(&k, off)) {
                if !ctl.emit(hit) {
                    return;
                }
            }
        }
    }
}

fn salt_worker(job: &Job, ctl: &Ctl) {
    let Mode::Create2 { deployer, init_hash, salt_prefix } = &job.mode else { return };
    let pat = &job.pattern;
    const STEP: u64 = 1 << 16;
    while !ctl.stopped() {
        let mut blk = Create2Block::new(deployer, &salt_base(salt_prefix), init_hash);
        let mut ctr = 0u64;
        while !ctl.stopped() && ctr < (1 << 40) {
            for c in ctr..ctr + STEP {
                if pat.matches_digits(&blk.address(c)) {
                    if let Some(hit) = verify_salt(job, &blk.salt()) {
                        if !ctl.emit(hit) {
                            return;
                        }
                    }
                }
            }
            ctr += STEP;
            ctl.add_attempts(STEP);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use addrgen_core::hexpat::HexPattern;

    #[test]
    fn every_batch_point_is_the_right_address() {
        let k: Scalar = *NonZeroScalar::random(&mut OsRng);
        let mut d = vec![FieldElement::ZERO; HALF];
        let mut pre = vec![FieldElement::ZERO; HALF];
        let mut seen = Vec::new();
        scan_batch(&k, &mut d, &mut pre, |x, y| {
            seen.push(hash::pubkey_address(&x.to_bytes(), &y.to_bytes()));
            false
        });
        assert_eq!(seen.len(), 2 * HALF + 1);
        // Order: centre, then +HALF, -HALF, +(HALF-1), -(HALF-1) ... +1, -1.
        let mut offsets = vec![0i64];
        for i in (1..=HALF as i64).rev() {
            offsets.push(i);
            offsets.push(-i);
        }
        for (addr, off) in seen.iter().zip(offsets) {
            assert_eq!(Some(*addr), crate::key_address(&offset_key(&k, off)), "offset {off}");
        }
    }

    #[test]
    fn finds_wallet_create_and_create2() {
        let pat = HexPattern::new("ab", "", false).unwrap();
        for mode in [
            Mode::Wallet,
            Mode::Create { nonce: 0 },
            Mode::Create { nonce: 300 },
            Mode::Create2 { deployer: [0x11; 20], init_hash: [0x22; 32], salt_prefix: vec![0x33; 20] },
        ] {
            let job = Job::new(mode.clone(), pat.clone()).unwrap();
            let run = start(job, 4, Some(3));
            let hits = run.collect(3);
            assert_eq!(hits.len(), 3, "{mode:?}");
            for h in &hits {
                let addr = h.fields[0].value.to_lowercase();
                assert!(addr.starts_with("0xab"), "{mode:?} {addr}");
                if let Mode::Create2 { .. } = mode {
                    assert!(h.get("Salt").unwrap().starts_with(&format!("0x{}", "33".repeat(20))));
                }
            }
        }
        // Exact EIP-55 case.
        let job = Job::new(Mode::Wallet, HexPattern::new("aB", "", true).unwrap()).unwrap();
        let hits = start(job, 4, Some(2)).collect(2);
        assert_eq!(hits.len(), 2);
        for h in hits {
            assert!(h.get("Address").unwrap().starts_with("0xaB"));
        }
    }
}
