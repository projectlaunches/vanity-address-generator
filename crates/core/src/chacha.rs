//! ChaCha20 (RFC 8439) as a seed generator shared by CPU and GPU.
//!
//! GPU engines don't get secrets from the host one by one: each launch gets a fresh 256-bit key from the OS CSPRNG and
//! every work item derives its seeds as ChaCha20(key, index). ChaCha20 is a PRF, so knowing one seed (e.g. a found
//! private key) reveals nothing about any other. A hit only reports its index; the host recomputes the seed here and
//! re-derives the address on the CPU before showing it.

#[inline(always)]
fn qr(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]); s[d] ^= s[a]; s[d] = s[d].rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]); s[b] ^= s[c]; s[b] = s[b].rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]); s[d] ^= s[a]; s[d] = s[d].rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]); s[b] ^= s[c]; s[b] = s[b].rotate_left(7);
}

/// One 64-byte ChaCha20 block.
pub fn block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut s = [0u32; 16];
    s[0] = 0x6170_7865; s[1] = 0x3320_646e; s[2] = 0x7962_2d32; s[3] = 0x6b20_6574;
    for i in 0..8 {
        s[4 + i] = u32::from_le_bytes(key[i * 4..i * 4 + 4].try_into().unwrap());
    }
    s[12] = counter;
    for i in 0..3 {
        s[13 + i] = u32::from_le_bytes(nonce[i * 4..i * 4 + 4].try_into().unwrap());
    }
    let init = s;
    for _ in 0..10 {
        qr(&mut s, 0, 4, 8, 12); qr(&mut s, 1, 5, 9, 13); qr(&mut s, 2, 6, 10, 14); qr(&mut s, 3, 7, 11, 15);
        qr(&mut s, 0, 5, 10, 15); qr(&mut s, 1, 6, 11, 12); qr(&mut s, 2, 7, 8, 13); qr(&mut s, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        out[i * 4..i * 4 + 4].copy_from_slice(&s[i].wrapping_add(init[i]).to_le_bytes());
    }
    out
}

/// Seed number `index` (32 bytes) under `key`: block index/2, first or second half. Matches `addrgen_seed` in CHACHA_CL.
pub fn seed(key: &[u8; 32], index: u64) -> [u8; 32] {
    let b = index >> 1;
    let mut nonce = [0u8; 12];
    nonce[..4].copy_from_slice(&((b >> 32) as u32).to_le_bytes());
    let blk = block(key, b as u32, &nonce);
    let mut out = [0u8; 32];
    out.copy_from_slice(&blk[(index as usize & 1) * 32..][..32]);
    out
}

/// OpenCL version of `seed` (identical output). Key is 8 little-endian words.
pub const CHACHA_CL: &str = r#"
#define CC_QR(a,b,c,d) a+=b; d^=a; d=rotate(d,16u); c+=d; b^=c; b=rotate(b,12u); a+=b; d^=a; d=rotate(d,8u); c+=d; b^=c; b=rotate(b,7u);
// 32-byte seed number `index` under key k[8]: writes 8 little-endian words.
static inline void addrgen_seed(__constant const uint *k, ulong index, uint *out) {
    ulong b = index >> 1;
    uint x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint x12=(uint)b, x13=(uint)(b>>32), x14=0u, x15=0u;
    uint i0=x0,i1=x1,i2=x2,i3=x3,i4=x4,i5=x5,i6=x6,i7=x7,i8=x8,i9=x9,i10=x10,i11=x11,i12=x12,i13=x13,i14=x14,i15=x15;
    #pragma unroll
    for (int r = 0; r < 10; r++) {
        CC_QR(x0,x4,x8,x12) CC_QR(x1,x5,x9,x13) CC_QR(x2,x6,x10,x14) CC_QR(x3,x7,x11,x15)
        CC_QR(x0,x5,x10,x15) CC_QR(x1,x6,x11,x12) CC_QR(x2,x7,x8,x13) CC_QR(x3,x4,x9,x14)
    }
    if ((index & 1) == 0) {
        out[0]=x0+i0; out[1]=x1+i1; out[2]=x2+i2; out[3]=x3+i3; out[4]=x4+i4; out[5]=x5+i5; out[6]=x6+i6; out[7]=x7+i7;
    } else {
        out[0]=x8+i8; out[1]=x9+i9; out[2]=x10+i10; out[3]=x11+i11; out[4]=x12+i12; out[5]=x13+i13; out[6]=x14+i14; out[7]=x15+i15;
    }
}
"#;

/// Key words for upload to the GPU (`__constant uint k[8]`).
pub fn key_words(key: &[u8; 32]) -> [u32; 8] {
    let mut w = [0u32; 8];
    for i in 0..8 {
        w[i] = u32::from_le_bytes(key[i * 4..i * 4 + 4].try_into().unwrap());
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc8439_block_vector() {
        // RFC 8439 section 2.3.2.
        let key: [u8; 32] = core::array::from_fn(|i| i as u8);
        let nonce = [0, 0, 0, 0x09, 0, 0, 0, 0x4a, 0, 0, 0, 0];
        let out = block(&key, 1, &nonce);
        assert_eq!(
            hex::encode(out),
            "10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e\
             d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e"
        );
    }

    #[test]
    fn seeds_differ_and_are_deterministic() {
        let key = [7u8; 32];
        assert_eq!(seed(&key, 5), seed(&key, 5));
        assert_ne!(seed(&key, 4), seed(&key, 5));
        assert_ne!(seed(&key, 5), seed(&[8u8; 32], 5));
        assert_eq!(&block(&key, 2, &[0; 12])[32..], &seed(&key, 5));
    }
}
