//! Solana vanity addresses and bulk wallets.
//!
//! A Solana keypair is a 32-byte seed; the address is the ed25519 public key derived from it (SHA-512, clamp,
//! scalar × base point). Results are re-derived from the seed with ed25519-dalek before they are shown.

pub mod cpu;
pub mod gpu;

use addrgen_core::{b58pat::Base58Pattern, Device, Hit, Run};
use ed25519_dalek::SigningKey;

pub fn start(pattern: Base58Pattern, device: Device, max_hits: Option<u64>) -> Result<Run, String> {
    match device {
        Device::Cpu { threads } => Ok(cpu::start(pattern, threads.max(1), max_hits)),
        Device::Gpu { index } => gpu::start(pattern, index, max_hits),
    }
}

pub fn public_key(seed: &[u8; 32]) -> [u8; 32] {
    SigningKey::from_bytes(seed).verifying_key().to_bytes()
}

/// The result shown to the user: address + private key in the 64-byte base58 form wallets import (Phantom, Solflare).
pub fn hit_for_seed(seed: &[u8; 32]) -> Hit {
    let pk = public_key(seed);
    let mut full = [0u8; 64];
    full[..32].copy_from_slice(seed);
    full[32..].copy_from_slice(&pk);
    Hit::new().with("Address", bs58::encode(pk).into_string()).secret("Private key", bs58::encode(full).into_string())
}

/// Re-derive from the seed and check the pattern.
pub fn verify(pattern: &Base58Pattern, seed: &[u8; 32]) -> Option<Hit> {
    pattern.matches(&public_key(seed)).then(|| hit_for_seed(seed))
}

/// solana-keygen JSON (a 64-number array) from the base58 private key; None if it isn't a valid keypair.
pub fn keypair_json(private_key_b58: &str) -> Option<String> {
    let bytes = bs58::decode(private_key_b58.trim()).into_vec().ok()?;
    let seed: [u8; 32] = bytes.get(..32)?.try_into().ok()?;
    if bytes.len() != 64 || bytes[32..] != public_key(&seed) {
        return None;
    }
    Some(format!("[{}]", bytes.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(",")))
}

/// `count` independent random wallets into a CSV file (address,private_key).
pub fn start_mass(count: u64, threads: usize, out: addrgen_core::mass::MassOut) -> Result<Run, String> {
    addrgen_core::mass::start(count, threads, out, "address,private_key", |rng| {
        use rand::RngCore;
        let mut seed = [0u8; 32];
        rng.fill_bytes(&mut seed);
        let hit = hit_for_seed(&seed);
        let line = format!("{},{}\n", hit.fields[0].value, hit.fields[1].value);
        (line, hit)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_keypair() {
        // RFC 8032 test 1: seed 9d61b1… → public key d75a98…
        let seed: [u8; 32] = hex::decode("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60").unwrap().try_into().unwrap();
        assert_eq!(hex::encode(public_key(&seed)), "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a");
        let h = hit_for_seed(&seed);
        let json = keypair_json(h.get("Private key").unwrap()).unwrap();
        assert!(json.starts_with("[157,97,177,"));
        assert_eq!(json.matches(',').count(), 63);
        assert!(keypair_json("abc").is_none());
    }

    /// The saved file is what `solana-keygen` reads (checked against the real tool when installed).
    #[test]
    fn keypair_file_matches_solana_keygen() {
        let seed = addrgen_core::random32();
        let h = hit_for_seed(&seed);
        let json = keypair_json(h.get("Private key").unwrap()).unwrap();
        let path = std::env::temp_dir().join(format!("addrgen-test-{}.json", std::process::id()));
        std::fs::write(&path, &json).unwrap();
        match std::process::Command::new("solana-keygen").arg("pubkey").arg(&path).output() {
            Ok(out) => assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), h.get("Address").unwrap(), "{}", String::from_utf8_lossy(&out.stderr)),
            Err(_) => eprintln!("solana-keygen not installed, skipped"),
        }
        let _ = std::fs::remove_file(&path);
    }
}
