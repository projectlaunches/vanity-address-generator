//! Single-block keccak256 helpers for the hot loops (no hasher object, no buffering).

use tiny_keccak::keccakf;

/// Keccak-256 of `data` (at most 135 bytes, one block). Returns the 32-byte hash.
#[inline(always)]
pub fn keccak_short(data: &[u8]) -> [u8; 32] {
    debug_assert!(data.len() < 136);
    let mut block = [0u8; 136];
    block[..data.len()].copy_from_slice(data);
    block[data.len()] ^= 0x01;
    block[135] ^= 0x80;
    let mut s = [0u64; 25];
    for i in 0..17 {
        s[i] = u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
    }
    keccakf(&mut s);
    squeeze(&s)
}

#[inline(always)]
fn squeeze(s: &[u64; 25]) -> [u8; 32] {
    let mut h = [0u8; 32];
    for i in 0..4 {
        h[i * 8..i * 8 + 8].copy_from_slice(&s[i].to_le_bytes());
    }
    h
}

/// Address of an uncompressed public key (x, y big-endian): keccak256(x || y)[12..].
#[inline(always)]
pub fn pubkey_address(x: &[u8], y: &[u8]) -> [u8; 20] {
    let mut s = [0u64; 25];
    for i in 0..4 {
        s[i] = u64::from_le_bytes(x[i * 8..i * 8 + 8].try_into().unwrap());
        s[4 + i] = u64::from_le_bytes(y[i * 8..i * 8 + 8].try_into().unwrap());
    }
    s[8] = 0x01;
    s[16] = 0x80 << 56;
    keccakf(&mut s);
    let h = squeeze(&s);
    h[12..].try_into().unwrap()
}

/// RLP encoding of [deployer, nonce] (what CREATE hashes).
pub fn rlp_create(deployer: &[u8; 20], nonce: u64) -> Vec<u8> {
    let mut payload = Vec::with_capacity(31);
    payload.push(0x80 + 20);
    payload.extend_from_slice(deployer);
    if nonce == 0 {
        payload.push(0x80);
    } else if nonce < 0x80 {
        payload.push(nonce as u8);
    } else {
        let be = nonce.to_be_bytes();
        let skip = be.iter().take_while(|&&b| b == 0).count();
        payload.push(0x80 + (8 - skip) as u8);
        payload.extend_from_slice(&be[skip..]);
    }
    let mut out = Vec::with_capacity(payload.len() + 1);
    out.push(0xc0 + payload.len() as u8);
    out.extend_from_slice(&payload);
    out
}

/// Address of the contract a deployer creates with a plain CREATE at `nonce`.
pub fn create_address(deployer: &[u8; 20], nonce: u64) -> [u8; 20] {
    keccak_short(&rlp_create(deployer, nonce))[12..].try_into().unwrap()
}

/// CREATE2 address: keccak256(0xff ++ deployer ++ salt ++ keccak256(init_code))[12..].
pub fn create2_address(deployer: &[u8; 20], salt: &[u8; 32], init_hash: &[u8; 32]) -> [u8; 20] {
    let mut buf = [0u8; 85];
    buf[0] = 0xff;
    buf[1..21].copy_from_slice(deployer);
    buf[21..53].copy_from_slice(salt);
    buf[53..85].copy_from_slice(init_hash);
    keccak_short(&buf)[12..].try_into().unwrap()
}

/// CREATE hot loop: the RLP for [deployer, nonce] on the stack, only the deployer changes.
#[derive(Clone)]
pub struct CreateHasher {
    buf: [u8; 32],
    len: usize,
}

impl CreateHasher {
    pub fn new(nonce: u64) -> Self {
        let rlp = rlp_create(&[0u8; 20], nonce);
        let mut buf = [0u8; 32];
        buf[..rlp.len()].copy_from_slice(&rlp);
        CreateHasher { buf, len: rlp.len() }
    }
    #[inline(always)]
    pub fn address(&mut self, deployer: &[u8; 20]) -> [u8; 20] {
        self.buf[2..22].copy_from_slice(deployer);
        keccak_short(&self.buf[..self.len])[12..].try_into().unwrap()
    }
}

/// CREATE2 hot loop: a prepared padded block where only the last 8 salt bytes change.
pub struct Create2Block {
    block: [u8; 136],
}

/// Byte offset of the 8-byte counter at the end of the salt.
pub const CREATE2_COUNTER_AT: usize = 45;

impl Create2Block {
    pub fn new(deployer: &[u8; 20], salt: &[u8; 32], init_hash: &[u8; 32]) -> Self {
        let mut block = [0u8; 136];
        block[0] = 0xff;
        block[1..21].copy_from_slice(deployer);
        block[21..53].copy_from_slice(salt);
        block[53..85].copy_from_slice(init_hash);
        block[85] ^= 0x01;
        block[135] ^= 0x80;
        Create2Block { block }
    }
    pub fn set_salt(&mut self, salt: &[u8; 32]) {
        self.block[21..53].copy_from_slice(salt);
    }
    /// Address for the current salt with its last 8 bytes replaced by `counter` (big-endian).
    #[inline(always)]
    pub fn address(&mut self, counter: u64) -> [u8; 20] {
        self.block[CREATE2_COUNTER_AT..CREATE2_COUNTER_AT + 8].copy_from_slice(&counter.to_be_bytes());
        let mut s = [0u64; 25];
        for i in 0..17 {
            s[i] = u64::from_le_bytes(self.block[i * 8..i * 8 + 8].try_into().unwrap());
        }
        keccakf(&mut s);
        squeeze(&s)[12..].try_into().unwrap()
    }
    /// The 17 rate lanes (little-endian u64) of the padded block, counter bytes as currently set.
    pub fn lanes(&self) -> [u64; 17] {
        std::array::from_fn(|i| u64::from_le_bytes(self.block[i * 8..i * 8 + 8].try_into().unwrap()))
    }
    pub fn salt(&self) -> [u8; 32] {
        self.block[21..53].try_into().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keccak_matches_reference() {
        for len in [0usize, 1, 20, 64, 85, 135] {
            let data: Vec<u8> = (0..len).map(|i| (i * 7 + 3) as u8).collect();
            assert_eq!(keccak_short(&data), addrgen_core::keccak256(&data), "len {len}");
        }
        assert_eq!(hex::encode(keccak_short(b"")), "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470");
    }

    #[test]
    fn create_addresses() {
        // Known: 0x6ac7ea33f8831ea9dcc53393aaa88b25a785dbf0 deploys 0xcd234a471b72ba2f1ccf0a70fcaba648a5eecd8d at nonce 0,
        // 0x343c43a37d37dff08ae8c4a11544c718abb4fcf8 at 1 (common test vectors).
        let d: [u8; 20] = hex::decode("6ac7ea33f8831ea9dcc53393aaa88b25a785dbf0").unwrap().try_into().unwrap();
        assert_eq!(hex::encode(create_address(&d, 0)), "cd234a471b72ba2f1ccf0a70fcaba648a5eecd8d");
        assert_eq!(hex::encode(create_address(&d, 1)), "343c43a37d37dff08ae8c4a11544c718abb4fcf8");
        assert_eq!(hex::encode(create_address(&d, 2)), "f778b86fa74e846c4f0a1fbd1335fe81c00a0c91");
        assert_eq!(hex::encode(create_address(&d, 3)), "fffd933a0bc612844eaf0c6fe3e5b8e9b6c1d19c");
        // Multi-byte nonces encode as 0x80+len followed by big-endian bytes.
        assert_eq!(rlp_create(&d, 0x7f).last(), Some(&0x7f));
        assert_eq!(&rlp_create(&d, 0x80)[22..], &[0x81, 0x80]);
        assert_eq!(&rlp_create(&d, 0x0102)[22..], &[0x82, 0x01, 0x02]);
        for n in [0u64, 1, 0x7f, 0x80, 0xffff, u64::MAX] {
            assert_eq!(CreateHasher::new(n).address(&d), create_address(&d, n));
        }
    }

    #[test]
    fn create2_vectors() {
        // EIP-1014 examples.
        let zero20 = [0u8; 20];
        let zero32 = [0u8; 32];
        let h = |code: &[u8]| addrgen_core::keccak256(code);
        assert_eq!(hex::encode(create2_address(&zero20, &zero32, &h(&[0x00]))), "4d1a2e2bb4f88f0250f26ffff098b0b30b26bf38");
        let d: [u8; 20] = hex::decode("deadbeef00000000000000000000000000000000").unwrap().try_into().unwrap();
        assert_eq!(hex::encode(create2_address(&d, &zero32, &h(&[0x00]))), "b928f69bb1d91cd65274e3c79d8986362984fda3");
        let salt: [u8; 32] = hex::decode("000000000000000000000000feed000000000000000000000000000000000000").unwrap().try_into().unwrap();
        assert_eq!(hex::encode(create2_address(&d, &salt, &h(&[0x00]))), "d04116cdd17bebe565eb2422f2497e06cc1c9833");
        let mut blk = Create2Block::new(&d, &salt, &h(&[0x00]));
        let mut s2 = salt;
        s2[24..].copy_from_slice(&42u64.to_be_bytes());
        assert_eq!(blk.address(42), create2_address(&d, &s2, &h(&[0x00])));
    }
}
