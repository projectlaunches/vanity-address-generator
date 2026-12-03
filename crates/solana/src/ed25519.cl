// Solana vanity search: seed (ChaCha20 under a secret per-run key) -> SHA-512 -> clamp -> scalar * B -> base58 check.
// Field: p = 2^255 - 19, 8 x 32-bit little-endian limbs, kept < 2^256 ("weak") and fully reduced only for output.
// Needs from the host: KPT (keys per thread), MAX_FOUND, SUF_N, SUF_MOD, SUF_MASKS, PRE_N, PRE_IV (intervals),
// SHA512_K, addrgen_seed().

static inline void fe_mul(uint *r, const uint *a, const uint *b) {
    uint t[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) t[i] = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        ulong c = 0;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            c += (ulong)a[i] * b[j] + t[i + j];
            t[i + j] = (uint)c;
            c >>= 32;
        }
        t[i + 8] = (uint)c;
    }
    // 2^256 = 38 (mod p)
    ulong c = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        c += (ulong)t[8 + i] * 38 + t[i];
        t[i] = (uint)c;
        c >>= 32;
    }
    c = (ulong)t[0] + c * 38;
    r[0] = (uint)c;
    c >>= 32;
    #pragma unroll
    for (int i = 1; i < 8; i++) {
        c += t[i];
        r[i] = (uint)c;
        c >>= 32;
    }
    if (c) {
        c = (ulong)r[0] + 38;
        r[0] = (uint)c;
        c >>= 32;
        for (int i = 1; i < 8 && c; i++) {
            c += r[i];
            r[i] = (uint)c;
            c >>= 32;
        }
    }
}

static inline void fe_sqr(uint *r, const uint *a) { fe_mul(r, a, a); }

static inline void fe_add(uint *r, const uint *a, const uint *b) {
    ulong c = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        c += (ulong)a[i] + b[i];
        r[i] = (uint)c;
        c >>= 32;
    }
    if (c) {
        c = (ulong)r[0] + 38;
        r[0] = (uint)c;
        c >>= 32;
        for (int i = 1; i < 8 && c; i++) {
            c += r[i];
            r[i] = (uint)c;
            c >>= 32;
        }
    }
}

// 32-bit borrow arithmetic only: Intel's compiler mis-handled the 64-bit "(t >> 63)" borrow version.
static inline void fe_sub(uint *r, const uint *a, const uint *b) {
    uint br = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint ai = a[i], bi = b[i];
        uint d = ai - bi;
        uint nb = (uint)(ai < bi) | (uint)(d < br);
        r[i] = d - br;
        br = nb;
    }
    // wrapped by +2^256 = +38 too much (twice at most)
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        uint m = 38u & (0u - br);
        uint d = r[0];
        r[0] = d - m;
        br = (uint)(d < m);
        #pragma unroll
        for (int i = 1; i < 8; i++) {
            d = r[i];
            r[i] = d - br;
            br = (uint)(d < br);
        }
    }
}

// Fully reduce to [0, p).
static inline void fe_normalize(uint *a) {
    // fold bit 255: 2^255 = 19
    uint top = a[7] >> 31;
    a[7] &= 0x7fffffff;
    ulong c = (ulong)a[0] + top * 19;
    a[0] = (uint)c;
    c >>= 32;
    for (int i = 1; i < 8; i++) {
        c += a[i];
        a[i] = (uint)c;
        c >>= 32;
    }
    // now a < 2^255 + 19; subtract p if a >= p  (a + 19 >= 2^255)
    uint s[8];
    c = (ulong)a[0] + 19;
    s[0] = (uint)c;
    c >>= 32;
    for (int i = 1; i < 8; i++) {
        c += a[i];
        s[i] = (uint)c;
        c >>= 32;
    }
    if (s[7] >> 31) {
        s[7] &= 0x7fffffff;
        for (int i = 0; i < 8; i++) a[i] = s[i];
    }
}

static inline void fe_copy(uint *r, const uint *a) {
    #pragma unroll
    for (int i = 0; i < 8; i++) r[i] = a[i];
}

static inline void fe_sqr_n(uint *r, int n) {
    for (int j = 0; j < n; j++) fe_sqr(r, r);
}

// z^(p-2), the ref10 chain.
static inline void fe_inv(uint *out, const uint *z) {
    uint z2[8], z9[8], z11[8], z2_5_0[8], z2_10_0[8], z2_20_0[8], z2_50_0[8], z2_100_0[8], t[8];
    fe_sqr(z2, z);
    fe_sqr(t, z2); fe_sqr(t, t);
    fe_mul(z9, t, z);
    fe_mul(z11, z9, z2);
    fe_sqr(t, z11);
    fe_mul(z2_5_0, t, z9);
    fe_copy(t, z2_5_0); fe_sqr_n(t, 5); fe_mul(z2_10_0, t, z2_5_0);
    fe_copy(t, z2_10_0); fe_sqr_n(t, 10); fe_mul(z2_20_0, t, z2_10_0);
    fe_copy(t, z2_20_0); fe_sqr_n(t, 20); fe_mul(t, t, z2_20_0);
    fe_sqr_n(t, 10); fe_mul(z2_50_0, t, z2_10_0);
    fe_copy(t, z2_50_0); fe_sqr_n(t, 50); fe_mul(z2_100_0, t, z2_50_0);
    fe_copy(t, z2_100_0); fe_sqr_n(t, 100); fe_mul(t, t, z2_100_0);
    fe_sqr_n(t, 50); fe_mul(t, t, z2_50_0);
    fe_sqr_n(t, 5); fe_mul(out, t, z11);
}

// ---- SHA-512 of a 32-byte message (one block) ----
#define ROTR64(x, n) rotate((ulong)(x), (ulong)(64 - (n)))
#define S0(x) (ROTR64(x, 28) ^ ROTR64(x, 34) ^ ROTR64(x, 39))
#define S1(x) (ROTR64(x, 14) ^ ROTR64(x, 18) ^ ROTR64(x, 41))
#define s0(x) (ROTR64(x, 1) ^ ROTR64(x, 8) ^ ((x) >> 7))
#define s1(x) (ROTR64(x, 19) ^ ROTR64(x, 61) ^ ((x) >> 6))
#define CH(x, y, z) (((x) & (y)) ^ (~(x) & (z)))
#define MAJ(x, y, z) (((x) & (y)) ^ ((x) & (z)) ^ ((y) & (z)))

static inline ulong bswap64(ulong x) { return as_ulong(as_uchar8(x).s76543210); }

// seed: 8 little-endian words. out: first 4 digest words (big-endian u64), i.e. digest bytes 0..32.
static inline void sha512_32(const uint *seed, ulong *out) {
    ulong w[16];
    #pragma unroll
    for (int i = 0; i < 4; i++) w[i] = bswap64((ulong)seed[2 * i] | ((ulong)seed[2 * i + 1] << 32));
    w[4] = 0x8000000000000000UL;
    #pragma unroll
    for (int i = 5; i < 15; i++) w[i] = 0;
    w[15] = 256;
    ulong a = 0x6a09e667f3bcc908UL, b = 0xbb67ae8584caa73bUL, c = 0x3c6ef372fe94f82bUL, d = 0xa54ff53a5f1d36f1UL;
    ulong e = 0x510e527fade682d1UL, f = 0x9b05688c2b3e6c1fUL, g = 0x1f83d9abfb41bd6bUL, h = 0x5be0cd19137e2179UL;
    #pragma unroll
    for (int i = 0; i < 80; i++) {
        ulong wi;
        if (i < 16) {
            wi = w[i];
        } else {
            wi = s1(w[(i - 2) & 15]) + w[(i - 7) & 15] + s0(w[(i - 15) & 15]) + w[i & 15];
            w[i & 15] = wi;
        }
        ulong t1 = h + S1(e) + CH(e, f, g) + SHA512_K[i] + wi;
        ulong t2 = S0(a) + MAJ(a, b, c);
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    out[0] = a + 0x6a09e667f3bcc908UL;
    out[1] = b + 0xbb67ae8584caa73bUL;
    out[2] = c + 0x3c6ef372fe94f82bUL;
    out[3] = d + 0xa54ff53a5f1d36f1UL;
}

// ---- Fixed-base multiplication: radix 256, table[i][j] = j * 256^i * B as (y+x, y-x, 2dxy), 24 limbs ----
// Result in projective X, Y, Z (T dropped at the end).
static inline void scalar_base(__global const uint *table, const ulong *dg, uint *X, uint *Y, uint *Z) {
    uint T[8], A[8], Bv[8], C[8], D[8], q[8];
    #pragma unroll
    for (int w = 0; w < 8; w++) { X[w] = 0; Y[w] = w == 0; Z[w] = w == 0; T[w] = 0; }
    for (int i = 0; i < 32; i++) {
        uint byte = (uint)(dg[i >> 3] >> (56 - 8 * (i & 7))) & 0xff;
        if (i == 0) byte &= 248;
        if (i == 31) byte = (byte & 127) | 64;
        __global const uint *e = table + ((uint)i * 256 + byte) * 24;
        // ref10 ge_madd + p1p1 -> p3
        fe_add(A, Y, X);
        fe_sub(Bv, Y, X);
        #pragma unroll
        for (int w = 0; w < 8; w++) q[w] = e[w];
        fe_mul(A, A, q);
        #pragma unroll
        for (int w = 0; w < 8; w++) q[w] = e[8 + w];
        fe_mul(Bv, Bv, q);
        #pragma unroll
        for (int w = 0; w < 8; w++) q[w] = e[16 + w];
        fe_mul(C, q, T);
        fe_add(D, Z, Z);
        uint x1[8], y1[8], z1[8], t1[8];
        fe_sub(x1, A, Bv);
        fe_add(y1, A, Bv);
        fe_add(z1, D, C);
        fe_sub(t1, D, C);
        fe_mul(X, x1, t1);
        fe_mul(Y, y1, z1);
        fe_mul(Z, z1, t1);
        if (i < 31) fe_mul(T, x1, y1);
    }
}

static inline bool matches(const uint *pk) {
#if SUF_N > 0
    {
        ulong r = 0;
        #pragma unroll
        for (int k = 0; k < 32; k++) r = (r * 256 + ((pk[k >> 2] >> (8 * (k & 3))) & 0xff)) % SUF_MOD;
        #pragma unroll
        for (int j = 0; j < SUF_N; j++) {
            if (((SUF_MASKS[j] >> (r % 58)) & 1) == 0) return false;
            r /= 58;
        }
    }
#endif
#if PRE_N > 0
    {
        uint wv[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) wv[i] = as_uint(as_uchar4(pk[i]).wzyx); // big-endian number words
        bool hit = false;
        for (int n = 0; n < PRE_N && !hit; n++) {
            // lo <= N < hi, words most significant first
            int ge = 1, lt = 0;
            for (int i = 0; i < 8; i++) {
                uint lo = PRE_IV[n * 16 + i];
                if (wv[i] != lo) { ge = wv[i] > lo; break; }
            }
            for (int i = 0; i < 8; i++) {
                uint hi = PRE_IV[n * 16 + 8 + i];
                if (wv[i] != hi) { lt = wv[i] < hi; break; }
            }
            hit = ge && lt;
        }
        if (!hit) return false;
    }
#endif
    return true;
}

// Compressed public key (32 bytes as 8 little-endian words) from projective X, Y and 1/Z.
static inline void compress(uint *pk, const uint *X, const uint *Y, const uint *zinv) {
    uint x[8];
    fe_mul(x, X, zinv);
    fe_mul(pk, Y, zinv);
    fe_normalize(x);
    fe_normalize(pk);
    pk[7] |= (x[0] & 1) << 31;
}

// KPT keys per thread, indices base + gid*KPT + b. One inversion per thread (Montgomery's trick).
// scratch: per key X, Y, Z, prefix product (32 words), limb-major per thread so accesses coalesce.
__kernel void sol_step(__constant uint *ck, ulong base, __global const uint *table, __global uint *scratch,
                       __global uint *count, __global ulong *found) {
    uint gid = get_global_id(0), T = get_global_size(0);
    uint seed[8], X[8], Y[8], Z[8], acc[8], inv[8], invb[8], t[8], pk[8];
    ulong dg[4];
    #define SC(b, f, w) scratch[(((b) * 4 + (f)) * 8 + (w)) * T + gid]
    #pragma unroll
    for (int w = 0; w < 8; w++) acc[w] = w == 0;
    for (int b = 0; b < KPT; b++) {
        ulong idx = base + (ulong)gid * KPT + b;
        addrgen_seed(ck, idx, seed);
        sha512_32(seed, dg);
        scalar_base(table, dg, X, Y, Z);
        fe_mul(acc, acc, Z);
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            SC(b, 0, w) = X[w];
            SC(b, 1, w) = Y[w];
            SC(b, 2, w) = Z[w];
            SC(b, 3, w) = acc[w];
        }
    }
    fe_inv(inv, acc);
    for (int b = KPT - 1; b >= 0; b--) {
        if (b > 0) {
            #pragma unroll
            for (int w = 0; w < 8; w++) t[w] = SC(b - 1, 3, w);
            fe_mul(invb, inv, t);
        } else {
            fe_copy(invb, inv);
        }
        #pragma unroll
        for (int w = 0; w < 8; w++) { X[w] = SC(b, 0, w); Y[w] = SC(b, 1, w); Z[w] = SC(b, 2, w); }
        fe_mul(inv, inv, Z);
        compress(pk, X, Y, invb);
        if (matches(pk)) {
            uint i = atomic_inc(count);
            if (i < MAX_FOUND) found[i] = base + (ulong)gid * KPT + b;
        }
    }
}

// Test helper: the public key for index base + gid.
__kernel void sol_pub(__constant uint *ck, ulong base, __global const uint *table, __global uint *out) {
    uint gid = get_global_id(0);
    uint seed[8], X[8], Y[8], Z[8], zi[8], pk[8];
    ulong dg[4];
    addrgen_seed(ck, base + gid, seed);
    sha512_32(seed, dg);
    scalar_base(table, dg, X, Y, Z);
    fe_inv(zi, Z);
    compress(pk, X, Y, zi);
    for (int w = 0; w < 8; w++) out[gid * 8 + w] = pk[w];
}
