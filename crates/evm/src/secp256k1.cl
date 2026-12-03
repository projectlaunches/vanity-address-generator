// secp256k1 field arithmetic (8 x 32-bit little-endian limbs) and the EVM wallet / CREATE search kernel.
// p = 2^256 - 0x1000003D1. Values are kept "weakly reduced" (< 2^256) and fully reduced only before hashing.
// Needs: H (points per side), MAX_FOUND, CREATE (0/1), KECCAK_F_UNROLLED.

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
    // lo + hi * 977
    uint u[8];
    ulong c = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        c += (ulong)t[8 + i] * 977 + t[i];
        u[i] = (uint)c;
        c >>= 32;
    }
    ulong top = c;
    // + hi << 32
    c = 0;
    #pragma unroll
    for (int i = 1; i < 8; i++) {
        c += (ulong)u[i] + t[7 + i];
        u[i] = (uint)c;
        c >>= 32;
    }
    top += c + t[15];
    // fold top * 2^256 = top * (2^32 + 977)
    c = (ulong)u[0] + top * 977;
    r[0] = (uint)c;
    c >>= 32;
    c += (ulong)u[1] + top;
    r[1] = (uint)c;
    c >>= 32;
    #pragma unroll
    for (int i = 2; i < 8; i++) {
        c += u[i];
        r[i] = (uint)c;
        c >>= 32;
    }
    if (c) {
        c = (ulong)r[0] + 977;
        r[0] = (uint)c;
        c >>= 32;
        c += (ulong)r[1] + 1;
        r[1] = (uint)c;
        c >>= 32;
        for (int i = 2; i < 8 && c; i++) {
            c += r[i];
            r[i] = (uint)c;
            c >>= 32;
        }
    }
}

static inline void fe_sqr(uint *r, const uint *a) { fe_mul(r, a, a); }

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
    // wrapped: + p  ==  - 0x1000003D1 (mod 2^256)
    uint m0 = 977u & (0u - br), m1 = br;
    uint d = r[0];
    r[0] = d - m0;
    br = (uint)(d < m0);
    d = r[1];
    uint nb = (uint)(d < m1) | (uint)(d - m1 < br);
    r[1] = d - m1 - br;
    br = nb;
    #pragma unroll
    for (int i = 2; i < 8; i++) {
        d = r[i];
        r[i] = d - br;
        br = (uint)(d < br);
    }
}

static inline void fe_add(uint *r, const uint *a, const uint *b) {
    ulong c = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        c += (ulong)a[i] + b[i];
        r[i] = (uint)c;
        c >>= 32;
    }
    if (c) {
        c = (ulong)r[0] + 977;
        r[0] = (uint)c;
        c >>= 32;
        c += (ulong)r[1] + 1;
        r[1] = (uint)c;
        c >>= 32;
        for (int i = 2; i < 8 && c; i++) {
            c += r[i];
            r[i] = (uint)c;
            c >>= 32;
        }
    }
}

// Fully reduce to [0, p).
static inline void fe_normalize(uint *a) {
    bool ge = a[7] == 0xffffffff && a[6] == 0xffffffff && a[5] == 0xffffffff && a[4] == 0xffffffff && a[3] == 0xffffffff &&
              a[2] == 0xffffffff && (a[1] > 0xfffffffe || (a[1] == 0xfffffffe && a[0] >= 0xfffffc2f));
    if (ge) {
        ulong c = (ulong)a[0] + 977;
        a[0] = (uint)c;
        c >>= 32;
        c += (ulong)a[1] + 1;
        a[1] = (uint)c;
        c >>= 32;
        for (int i = 2; i < 8; i++) {
            c += a[i];
            a[i] = (uint)c;
            c >>= 32;
        }
    }
}

static inline void fe_sqr_n(uint *r, int n) {
    for (int j = 0; j < n; j++) fe_sqr(r, r);
}

static inline void fe_copy(uint *r, const uint *a) {
    #pragma unroll
    for (int i = 0; i < 8; i++) r[i] = a[i];
}

// a^(p-2), the addition chain from libsecp256k1.
static inline void fe_inv(uint *r, const uint *a) {
    uint x2[8], x3[8], x6[8], x9[8], x11[8], x22[8], x44[8], x88[8], x176[8], x220[8], x223[8], t1[8];
    fe_sqr(x2, a); fe_mul(x2, x2, a);
    fe_sqr(x3, x2); fe_mul(x3, x3, a);
    fe_copy(x6, x3); fe_sqr_n(x6, 3); fe_mul(x6, x6, x3);
    fe_copy(x9, x6); fe_sqr_n(x9, 3); fe_mul(x9, x9, x3);
    fe_copy(x11, x9); fe_sqr_n(x11, 2); fe_mul(x11, x11, x2);
    fe_copy(x22, x11); fe_sqr_n(x22, 11); fe_mul(x22, x22, x11);
    fe_copy(x44, x22); fe_sqr_n(x44, 22); fe_mul(x44, x44, x22);
    fe_copy(x88, x44); fe_sqr_n(x88, 44); fe_mul(x88, x88, x44);
    fe_copy(x176, x88); fe_sqr_n(x176, 88); fe_mul(x176, x176, x88);
    fe_copy(x220, x176); fe_sqr_n(x220, 44); fe_mul(x220, x220, x44);
    fe_copy(x223, x220); fe_sqr_n(x223, 3); fe_mul(x223, x223, x3);
    fe_copy(t1, x223); fe_sqr_n(t1, 23); fe_mul(t1, t1, x22);
    fe_sqr_n(t1, 5); fe_mul(t1, t1, a);
    fe_sqr_n(t1, 3); fe_mul(t1, t1, x2);
    fe_sqr_n(t1, 2); fe_mul(r, t1, a);
}

static inline uint bswap32(uint x) { return as_uint(as_uchar4(x).wzyx); }
// Big-endian 32-byte encoding of limbs (hi, lo) as one little-endian keccak lane.
#define LANE(v, hi, lo) ((ulong)bswap32(v[hi]) | ((ulong)bswap32(v[lo]) << 32))

typedef struct {
    ulong m1, v1, m2, v2, m3, v3;
    ulong t0, t2, t3; // CREATE: constant RLP bytes in block lanes 0, 2, 3
} Target;

static inline void check(uint *x, uint *y, int off, uint gid, const Target *tg, __global uint *count, __global ulong *found) {
    fe_normalize(x);
    fe_normalize(y);
    ulong a0 = LANE(x, 7, 6), a1 = LANE(x, 5, 4), a2 = LANE(x, 3, 2), a3 = LANE(x, 1, 0);
    ulong a4 = LANE(y, 7, 6), a5 = LANE(y, 5, 4), a6 = LANE(y, 3, 2), a7 = LANE(y, 1, 0);
    ulong a8 = 1, a9 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0, a14 = 0, a15 = 0, a16 = 0x8000000000000000UL;
    ulong a17 = 0, a18 = 0, a19 = 0, a20 = 0, a21 = 0, a22 = 0, a23 = 0, a24 = 0;
    KECCAK_F_UNROLLED
#if CREATE
    {
        // keccak(rlp([address, nonce])): the address is hash bytes 12..32 = top half of lane 1, lanes 2, 3.
        ulong h1 = a1, h2 = a2, h3 = a3;
        a0 = tg->t0 | ((h1 >> 32) << 16) | ((h2 & 0xffff) << 48);
        a1 = (h2 >> 16) | ((h3 & 0xffff) << 48);
        a2 = (h3 >> 16) | tg->t2;
        a3 = tg->t3;
        a4 = 0; a5 = 0; a6 = 0; a7 = 0; a8 = 0; a9 = 0; a10 = 0; a11 = 0; a12 = 0; a13 = 0; a14 = 0; a15 = 0;
        a16 = 0x8000000000000000UL;
        a17 = 0; a18 = 0; a19 = 0; a20 = 0; a21 = 0; a22 = 0; a23 = 0; a24 = 0;
        KECCAK_F_UNROLLED
    }
#endif
    if ((a1 & tg->m1) == tg->v1 && (a2 & tg->m2) == tg->v2 && (a3 & tg->m3) == tg->v3) {
        uint i = atomic_inc(count);
        if (i < MAX_FOUND) found[i] = ((ulong)gid << 32) | (uint)(off + 0x10000);
    }
}

// One batch per thread: the keys centre-H ..= centre+H, then the centre moves by 2H+1.
// cen: 16 limbs per thread (x then y), limb-major ([limb * T + gid]) so loads coalesce.
// pre: H prefix products per thread, same layout. gt: (H+1) affine points: i*G for i = 1..H, then (2H+1)*G.
__kernel void evm_step(__global uint *cen, __global uint *pre, __constant uint *gt,
                       ulong m1, ulong v1, ulong m2, ulong v2, ulong m3, ulong v3, ulong t0, ulong t2, ulong t3,
                       __global uint *count, __global ulong *found) {
    uint gid = get_global_id(0), T = get_global_size(0);
    Target tg = {m1, v1, m2, v2, m3, v3, t0, t2, t3};
    uint px[8], py[8], x3[8], y3[8], lam[8], t[8], d[8], acc[8], inv[8], invi[8], qx[8], qy[8];
    #pragma unroll
    for (int w = 0; w < 8; w++) {
        px[w] = cen[w * T + gid];
        py[w] = cen[(8 + w) * T + gid];
    }
    fe_copy(x3, px);
    fe_copy(y3, py);
    check(x3, y3, 0, gid, &tg, count, found);

    #pragma unroll
    for (int w = 0; w < 8; w++) acc[w] = w == 0 ? 1 : 0;
    for (int i = 0; i < H; i++) {
        #pragma unroll
        for (int w = 0; w < 8; w++) qx[w] = gt[i * 16 + w];
        fe_sub(d, qx, px);
        fe_mul(acc, acc, d);
        #pragma unroll
        for (int w = 0; w < 8; w++) pre[(i * 8 + w) * T + gid] = acc[w];
    }
    #pragma unroll
    for (int w = 0; w < 8; w++) qx[w] = gt[H * 16 + w];
    fe_sub(d, qx, px);
    fe_mul(acc, acc, d);
    fe_inv(inv, acc);

    // New centre = P + (2H+1)G.
    uint nx[8], ny[8];
    #pragma unroll
    for (int w = 0; w < 8; w++) {
        t[w] = pre[((H - 1) * 8 + w) * T + gid];
        qy[w] = gt[H * 16 + 8 + w];
    }
    fe_mul(invi, inv, t);
    fe_mul(inv, inv, d);
    fe_sub(lam, qy, py);
    fe_mul(lam, lam, invi);
    fe_sqr(nx, lam);
    fe_sub(nx, nx, px);
    fe_sub(nx, nx, qx);
    fe_sub(t, px, nx);
    fe_mul(ny, lam, t);
    fe_sub(ny, ny, py);

    for (int i = H - 1; i >= 0; i--) {
        if (i > 0) {
            #pragma unroll
            for (int w = 0; w < 8; w++) t[w] = pre[((i - 1) * 8 + w) * T + gid];
            fe_mul(invi, inv, t);
        } else {
            fe_copy(invi, inv);
        }
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            qx[w] = gt[i * 16 + w];
            qy[w] = gt[i * 16 + 8 + w];
        }
        fe_sub(d, qx, px);
        fe_mul(inv, inv, d);
        // P + (i+1)G
        fe_sub(lam, qy, py);
        fe_mul(lam, lam, invi);
        fe_sqr(x3, lam);
        fe_sub(x3, x3, px);
        fe_sub(x3, x3, qx);
        fe_sub(t, px, x3);
        fe_mul(y3, lam, t);
        fe_sub(y3, y3, py);
        check(x3, y3, i + 1, gid, &tg, count, found);
        // P - (i+1)G: slope -(qy + py) / (qx - px)
        fe_add(t, qy, py);
        fe_mul(t, t, invi);
        #pragma unroll
        for (int w = 0; w < 8; w++) lam[w] = 0;
        fe_sub(lam, lam, t);
        fe_sqr(x3, lam);
        fe_sub(x3, x3, px);
        fe_sub(x3, x3, qx);
        fe_sub(t, px, x3);
        fe_mul(y3, lam, t);
        fe_sub(y3, y3, py);
        check(x3, y3, -(i + 1), gid, &tg, count, found);
    }
    #pragma unroll
    for (int w = 0; w < 8; w++) {
        cen[w * T + gid] = nx[w];
        cen[(8 + w) * T + gid] = ny[w];
    }
}
