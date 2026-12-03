//! CPU engine: a fresh random seed per attempt (thread-local CSPRNG seeded from the OS), so no two keys are
//! related. The pattern's suffix is checked with a mod-58^N shortcut before any base58 encoding.

use crate::verify;
use addrgen_core::{b58pat::Base58Pattern, Ctl, Run};
use ed25519_dalek::SigningKey;
use rand::RngCore;
use std::sync::Arc;

pub fn start(pattern: Base58Pattern, threads: usize, max_hits: Option<u64>) -> Run {
    let (mut run, ctl) = Run::new(format!("CPU ({threads} threads)"), max_hits);
    let pattern = Arc::new(pattern);
    for _ in 0..threads {
        let (p, c) = (pattern.clone(), ctl.clone());
        run.add_worker(addrgen_core::spawn_background(move || worker(&p, &c)));
    }
    run
}

fn worker(pattern: &Base58Pattern, ctl: &Ctl) {
    let mut rng = rand::thread_rng();
    let mut seed = [0u8; 32];
    const BATCH: u64 = 2048;
    while !ctl.stopped() {
        for _ in 0..BATCH {
            rng.fill_bytes(&mut seed);
            let pk = SigningKey::from_bytes(&seed).verifying_key().to_bytes();
            if pattern.matches(&pk) {
                if let Some(hit) = verify(pattern, &seed) {
                    if !ctl.emit(hit) {
                        return;
                    }
                }
            }
        }
        ctl.add_attempts(BATCH);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_prefix_and_suffix() {
        for (p, s, ic) in [("", "ab", false), ("A", "", false), ("x", "Z", true)] {
            let pat = Base58Pattern::new(p, s, ic).unwrap();
            let hits = start(pat.clone(), 4, Some(2)).collect(2);
            assert_eq!(hits.len(), 2);
            for h in hits {
                let a = h.get("Address").unwrap();
                let ok = if ic {
                    a.to_lowercase().starts_with(&p.to_lowercase()) && a.to_lowercase().ends_with(&s.to_lowercase())
                } else {
                    a.starts_with(p) && a.ends_with(s)
                };
                assert!(ok, "{a}");
                assert!(crate::keypair_json(h.get("Private key").unwrap()).is_some());
            }
        }
    }
}
