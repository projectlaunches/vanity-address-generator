//! EVM address grinders.
//!
//! - Wallet: a private key whose address matches a pattern.
//! - CREATE: a deployer private key whose contract (deployed at a given nonce) matches.
//! - CREATE2: a salt that gives a matching address for a deployer + init code hash. No secrets involved.
//!
//! Every result is recomputed from scratch on the CPU (independent code path) before it is shown.

pub mod cpu;
pub mod gpu;
mod gpu_keys;
pub mod hash;

use addrgen_core::{checksum_address, hexpat::HexPattern, Device, Hit, Run};
use k256::elliptic_curve::sec1::ToEncodedPoint;
use k256::elliptic_curve::PrimeField;
use k256::{ProjectivePoint, Scalar};

#[derive(Debug, Clone)]
pub enum Mode {
    Wallet,
    Create { nonce: u64 },
    Create2 { deployer: [u8; 20], init_hash: [u8; 32], salt_prefix: Vec<u8> },
}

#[derive(Debug, Clone)]
pub struct Job {
    pub mode: Mode,
    pub pattern: HexPattern,
}

impl Job {
    pub fn new(mode: Mode, pattern: HexPattern) -> Result<Job, String> {
        if let Mode::Create2 { salt_prefix, .. } = &mode {
            if salt_prefix.len() > 20 {
                return Err("Salt prefix can be at most 20 bytes (40 hex characters)".into());
            }
        }
        Ok(Job { mode, pattern })
    }
}

/// Start a grind. `max_hits` stops the run after that many results.
pub fn start(job: Job, device: Device, max_hits: Option<u64>) -> Result<Run, String> {
    match device {
        Device::Cpu { threads } => Ok(cpu::start(job, threads.max(1), max_hits)),
        Device::Gpu { index } => gpu::start(job, index, max_hits),
    }
}

/// Parse a 20-byte address from hex (0x optional).
pub fn parse_address(s: &str) -> Result<[u8; 20], String> {
    let s = s.trim().trim_start_matches("0x").trim_start_matches("0X");
    let b = hex::decode(s).map_err(|_| "Deployer address must be 40 hex characters".to_string())?;
    b.try_into().map_err(|_| "Deployer address must be 40 hex characters".to_string())
}

/// Init code hash from either a 32-byte hash or the full init code (hashed here).
pub fn parse_init_hash(s: &str) -> Result<[u8; 32], String> {
    let s = s.trim().trim_start_matches("0x").trim_start_matches("0X");
    let b = hex::decode(s).map_err(|_| "Init code / hash must be hex".to_string())?;
    if b.is_empty() {
        return Err("Enter the init code hash (32 bytes) or the full init code".into());
    }
    Ok(if b.len() == 32 { b.try_into().unwrap() } else { addrgen_core::keccak256(&b) })
}

/// Address of a private key, computed with the plain (non-incremental) path.
pub fn key_address(key: &[u8; 32]) -> Option<[u8; 20]> {
    let k = Option::<Scalar>::from(Scalar::from_repr((*key).into()))?;
    if bool::from(k.is_zero()) {
        return None;
    }
    let p = (ProjectivePoint::GENERATOR * k).to_affine().to_encoded_point(false);
    let b = p.as_bytes();
    Some(addrgen_core::keccak256(&b[1..65])[12..].try_into().unwrap())
}

/// Independently re-derive a key-based result and build its Hit, or None if it does not match.
pub fn verify_key(job: &Job, key: &[u8; 32]) -> Option<Hit> {
    let addr = key_address(key)?;
    let key_hex = format!("0x{}", hex::encode(key));
    match &job.mode {
        Mode::Wallet => job.pattern.matches(&addr).then(|| Hit::new().with("Address", checksum_address(&addr)).secret("Private key", key_hex)),
        Mode::Create { nonce } => {
            let c = hash::create_address(&addr, *nonce);
            job.pattern.matches(&c).then(|| {
                Hit::new()
                    .with("Contract address", checksum_address(&c))
                    .with("Deployer address", checksum_address(&addr))
                    .with("Nonce", nonce.to_string())
                    .secret("Deployer private key", key_hex)
            })
        }
        Mode::Create2 { .. } => None,
    }
}

/// Independently re-derive a CREATE2 result.
pub fn verify_salt(job: &Job, salt: &[u8; 32]) -> Option<Hit> {
    let Mode::Create2 { deployer, init_hash, .. } = &job.mode else { return None };
    let a = hash::create2_address(deployer, salt, init_hash);
    job.pattern.matches(&a).then(|| {
        Hit::new()
            .with("Contract address", checksum_address(&a))
            .with("Salt", format!("0x{}", hex::encode(salt)))
            .with("Deployer", checksum_address(deployer))
            .with("Init code hash", format!("0x{}", hex::encode(init_hash)))
    })
}

/// A CREATE2 salt: [prefix][random to 24 bytes][8-byte counter]. The counter is filled in per attempt.
pub fn salt_base(prefix: &[u8]) -> [u8; 32] {
    let mut s = addrgen_core::random32();
    s[..prefix.len()].copy_from_slice(prefix);
    s[24..].fill(0);
    s
}

/// Generate `count` independent random wallets into a CSV file (address,private_key).
/// Shows the first few in the run's results. Each key is fresh from the OS-seeded CSPRNG; none are related.
pub fn start_mass(count: u64, threads: usize, out: addrgen_core::mass::MassOut) -> Result<Run, String> {
    addrgen_core::mass::start(count, threads, out, "address,private_key", |rng| {
        use rand::RngCore;
        loop {
            let mut key = [0u8; 32];
            rng.fill_bytes(&mut key);
            if let Some(a) = key_address(&key) {
                let addr = checksum_address(&a);
                let pk = format!("0x{}", hex::encode(key));
                let line = format!("{addr},{pk}\n");
                return (line, Hit::new().with("Address", addr).secret("Private key", pk));
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_address_matches_libsecp256k1() {
        use secp256k1::{PublicKey, Secp256k1, SecretKey};
        let secp = Secp256k1::new();
        for _ in 0..50 {
            let key = addrgen_core::random32();
            let sk = SecretKey::from_slice(&key).unwrap();
            let pk = PublicKey::from_secret_key(&secp, &sk).serialize_uncompressed();
            let want: [u8; 20] = addrgen_core::keccak256(&pk[1..])[12..].try_into().unwrap();
            assert_eq!(key_address(&key), Some(want));
        }
        // Key 1 is the generator: 0x7E5F4552091A69125d5DfCb7b8C2659029395Bdf.
        let mut one = [0u8; 32];
        one[31] = 1;
        assert_eq!(checksum_address(&key_address(&one).unwrap()), "0x7E5F4552091A69125d5DfCb7b8C2659029395Bdf");
        assert_eq!(key_address(&[0u8; 32]), None);
    }
}
