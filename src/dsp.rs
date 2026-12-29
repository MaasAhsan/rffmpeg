//! Pixel and transform kernels. Transforms work on 16 blocks at once: `Soa[pos][block]`.
pub type Soa = [[i16; 16]; 16];
pub const ZZ: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const MF: [[i32; 3]; 6] = [[13107, 5243, 8066], [11916, 4660, 7490], [10082, 4194, 6554], [9362, 3647, 5825], [8192, 3355, 5243], [7282, 2893, 4559]];
const DQ: [[i32; 3]; 6] = [[10, 16, 13], [11, 18, 14], [13, 20, 16], [14, 23, 18], [16, 25, 20], [18, 29, 23]];
#[inline(always)]
fn cls(p: usize) -> usize { match (p & 1, p >> 2 & 1) { (0, 0) => 0, (1, 1) => 1, _ => 2 } }

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// SAD of a w x h block (w is 16 or 8).
#[inline(always)]
pub fn sad(a: &[u8], sa: usize, b: &[u8], sb: usize, w: usize, h: usize) -> u32 {
    assert!(a.len() >= sa * (h - 1) + w && b.len() >= sb * (h - 1) + w);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: bounds asserted above; SSE2 is part of the build target.
    unsafe {
        let mut s = _mm_setzero_si128();
        for y in 0..h {
            let (pa, pb) = (a.as_ptr().add(y * sa), b.as_ptr().add(y * sb));
            let d = if w == 16 { _mm_sad_epu8(_mm_loadu_si128(pa as _), _mm_loadu_si128(pb as _)) }
                    else { _mm_sad_epu8(_mm_loadl_epi64(pa as _), _mm_loadl_epi64(pb as _)) };
            s = _mm_add_epi64(s, d);
        }
        return (_mm_cvtsi128_si64(s) + _mm_extract_epi64(s, 1)) as u32;
    }
    #[cfg(not(target_arch = "x86_64"))]
    { let mut s = 0; for y in 0..h { for x in 0..w { s += a[y * sa + x].abs_diff(b[y * sb + x]) as u32 } } s }
}

/// 4x4-Hadamard SATD of a w x h block (w is 16 or 8, h a multiple of 8).
#[inline(always)]
pub fn satd(a: &[u8], sa: usize, b: &[u8], sb: usize, w: usize, h: usize) -> u32 {
    assert!(a.len() >= sa * (h - 1) + w && b.len() >= sb * (h - 1) + w);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: bounds asserted above; AVX2 is part of the build target and checked at start-up.
    unsafe {
        let ld = |p: *const u8, st: usize, y: usize| -> __m256i {
            if w == 16 { _mm256_cvtepu8_epi16(_mm_loadu_si128(p.add(y * st) as _)) }
            else { _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(_mm_loadl_epi64(p.add(y * st) as _), _mm_loadl_epi64(p.add((y + 4) * st) as _))) }
        };
        let one = _mm256_set1_epi16(1);
        let mut sum = _mm256_setzero_si256();
        let step = if w == 16 { 4 } else { 8 };
        let mut y = 0;
        while y < h {
            let d = |i: usize| _mm256_sub_epi16(ld(a.as_ptr(), sa, y + i), ld(b.as_ptr(), sb, y + i));
            let (d0, d1, d2, d3) = (d(0), d(1), d(2), d(3));
            let (a0, a1, a2, a3) = (_mm256_add_epi16(d0, d1), _mm256_sub_epi16(d0, d1), _mm256_add_epi16(d2, d3), _mm256_sub_epi16(d2, d3));
            for (p, q) in [(_mm256_add_epi16(a0, a2), _mm256_add_epi16(a1, a3)), (_mm256_sub_epi16(a0, a2), _mm256_sub_epi16(a1, a3))] {
                let (s, t) = (_mm256_hadd_epi16(p, q), _mm256_hsub_epi16(p, q));
                for v in [_mm256_hadd_epi16(s, t), _mm256_hsub_epi16(s, t)] {
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_abs_epi16(v), one));
                }
            }
            y += step;
        }
        let s = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
        return _mm_cvtsi128_si32(s) as u32 >> 1;
    }
    #[cfg(not(target_arch = "x86_64"))]
    { let mut s = 0; for y in (0..h).step_by(4) { for x in (0..w).step_by(4) { s += satd4(&a[y * sa + x..], sa, &b[y * sb + x..], sb) } } s }
}

pub fn satd4(a: &[u8], sa: usize, b: &[u8], sb: usize) -> u32 {
    let mut d = [0i32; 16];
    for y in 0..4 { for x in 0..4 { d[y * 4 + x] = a[y * sa + x] as i32 - b[y * sb + x] as i32 } }
    for (st, el) in [(4, 1), (1, 4)] { for i in 0..4 {
        let o = i * st; let (p, q, r, s) = (d[o], d[o + el], d[o + 2 * el], d[o + 3 * el]);
        let (a, b, c, e) = (p + q, p - q, r + s, r - s);
        d[o] = a + c; d[o + el] = b + e; d[o + 2 * el] = a - c; d[o + 3 * el] = b - e;
    } }
    d.iter().map(|v| v.unsigned_abs()).sum::<u32>() / 2
}

#[inline(always)]
fn each(f: impl Fn(usize) -> i16) -> [i16; 16] { let mut o = [0; 16]; for i in 0..16 { o[i] = f(i) } o }

#[inline(always)]
fn fwd(c: &mut Soa, o: usize, e: usize) {
    let (p0, p1, p2, p3) = (c[o], c[o + e], c[o + 2 * e], c[o + 3 * e]);
    let s03 = each(|i| p0[i] + p3[i]); let d03 = each(|i| p0[i] - p3[i]);
    let s12 = each(|i| p1[i] + p2[i]); let d12 = each(|i| p1[i] - p2[i]);
    c[o] = each(|i| s03[i] + s12[i]); c[o + e] = each(|i| 2 * d03[i] + d12[i]);
    c[o + 2 * e] = each(|i| s03[i] - s12[i]); c[o + 3 * e] = each(|i| d03[i] - 2 * d12[i]);
}
pub fn fdct(c: &mut Soa) { for y in 0..4 { fwd(c, y * 4, 1) } for x in 0..4 { fwd(c, x, 4) } }

#[inline(always)]
fn inv(c: &mut Soa, o: usize, e: usize) {
    let (p0, p1, p2, p3) = (c[o], c[o + e], c[o + 2 * e], c[o + 3 * e]);
    let z0 = each(|i| p0[i].wrapping_add(p2[i])); let z1 = each(|i| p0[i].wrapping_sub(p2[i]));
    let z2 = each(|i| (p1[i] >> 1).wrapping_sub(p3[i])); let z3 = each(|i| p1[i].wrapping_add(p3[i] >> 1));
    c[o] = each(|i| z0[i].wrapping_add(z3[i])); c[o + e] = each(|i| z1[i].wrapping_add(z2[i]));
    c[o + 2 * e] = each(|i| z1[i].wrapping_sub(z2[i])); c[o + 3 * e] = each(|i| z0[i].wrapping_sub(z3[i]));
}
/// Inverse transform including the final (x + 32) >> 6.
pub fn idct(c: &mut Soa) {
    for y in 0..4 { inv(c, y * 4, 1) }
    for x in 0..4 { inv(c, x, 4) }
    for r in c.iter_mut() { for v in r.iter_mut() { *v = v.wrapping_add(32) >> 6 } }
}

/// Quantize in place to levels. Returns bitmasks of blocks with any non-zero level and with any level beyond +-1.
/// `dz` is the rounding offset as a fraction of 256. Position 0 is skipped (zeroed) when `ac_only`.
pub fn quant(c: &mut Soa, qp: i32, dz: i32, ac_only: bool) -> (u32, u32) {
    let sh = 15 + qp / 6; let f = (dz << sh) >> 8; let m = &MF[qp as usize % 6];
    if ac_only { c[0] = [0; 16] }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: every row of `c` is 32 bytes; AVX2 is part of the build target and checked at start-up.
    unsafe {
        let ld = |r: &[i16; 16]| _mm256_loadu_si256(r.as_ptr() as _);
        // Largest magnitude per class that still rounds to zero: most blocks end here without a multiply.
        let t = m.map(|k| _mm256_set1_epi16((((1 << sh) - f - 1) / k).min(32767) as i16));
        let mut big = _mm256_setzero_si256();
        for p in 0..16 { big = _mm256_or_si256(big, _mm256_cmpgt_epi16(_mm256_abs_epi16(ld(&c[p])), t[cls(p)])) }
        let mask = |v| _mm256_movemask_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(v, v), 0xd8)) as u32 & 0xffff;
        let bits = mask(big); if bits == 0 { *c = [[0; 16]; 16]; return (0, 0) }
        let (one, mut two) = (_mm256_set1_epi16(1), _mm256_setzero_si256());
        let (vf, vs) = (_mm256_set1_epi32(f), _mm_cvtsi32_si128(sh));
        for p in ac_only as usize..16 {
            let v = ld(&c[p]); let a = _mm256_abs_epi16(v); let k = _mm256_set1_epi16(m[cls(p)] as i16);
            let (lo, hi) = (_mm256_mullo_epi16(a, k), _mm256_mulhi_epu16(a, k));
            let q = |x| _mm256_srl_epi32(_mm256_add_epi32(x, vf), vs);
            let r = _mm256_packs_epi32(q(_mm256_unpacklo_epi16(lo, hi)), q(_mm256_unpackhi_epi16(lo, hi)));
            two = _mm256_or_si256(two, _mm256_cmpgt_epi16(r, one));
            _mm256_storeu_si256(c[p].as_mut_ptr() as _, _mm256_sign_epi16(r, v));
        }
        return (bits, mask(two));
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let (mut any, mut two) = ([0i16; 16], [false; 16]);
        for p in ac_only as usize..16 { let mf = m[cls(p)]; for i in 0..16 {
            let v = c[p][i] as i32; let l = (v.abs() * mf + f) >> sh; c[p][i] = if v < 0 { -l } else { l } as i16; any[i] |= c[p][i]; two[i] |= l > 1;
        } }
        ((0..16).map(|i| ((any[i] != 0) as u32) << i).sum(), (0..16).map(|i| (two[i] as u32) << i).sum())
    }
}
/// Sum of squared deviations of an n x n block (n is 16 or 8).
pub fn variance(p: &[u8], st: usize, n: usize) -> u32 {
    assert!(p.len() >= st * (n - 1) + n);
    let (s, q): (u32, u32);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: bounds asserted above.
    unsafe {
        let z = _mm_setzero_si128(); let (mut a, mut b) = (z, _mm256_setzero_si256());
        for y in 0..n { let r = p.as_ptr().add(y * st); let v = if n == 16 { _mm_loadu_si128(r as _) } else { _mm_loadl_epi64(r as _) };
            a = _mm_add_epi64(a, _mm_sad_epu8(v, z)); let w = _mm256_cvtepu8_epi16(v); b = _mm256_add_epi32(b, _mm256_madd_epi16(w, w)) }
        s = (_mm_cvtsi128_si64(a) + _mm_extract_epi64(a, 1)) as u32;
        let t: [u32; 8] = std::mem::transmute(b); q = t.iter().sum();
    }
    #[cfg(not(target_arch = "x86_64"))]
    { let (mut a, mut b) = (0, 0); for y in 0..n { for &v in &p[y * st..y * st + n] { a += v as u32; b += v as u32 * v as u32 } } s = a; q = b }
    q - ((s as u64 * s as u64) / (n * n) as u64) as u32
}
#[inline(always)]
pub fn dequant(c: &mut Soa, qp: i32) {
    let d = &DQ[qp as usize % 6];
    for p in 0..16 { let k = (d[cls(p)] << (qp / 6)) as i16; for i in 0..16 { c[p][i] = c[p][i].wrapping_mul(k) } }
}
#[inline]
pub fn quant_dc(v: i32, qp: i32, dz: i32) -> i16 {
    let sh = 16 + qp / 6; let l = (v.abs() * MF[qp as usize % 6][0] + ((dz << sh) >> 8)) >> sh;
    (if v < 0 { -l } else { l }) as i16
}
pub fn had4(m: &mut [i32; 16]) {
    for (st, el) in [(4, 1), (1, 4)] { for i in 0..4 {
        let o = i * st; let (p, q, r, s) = (m[o], m[o + el], m[o + 2 * el], m[o + 3 * el]);
        let (a, b, c, d) = (p + s, p - s, q + r, q - r);
        m[o] = a + c; m[o + el] = b + d; m[o + 2 * el] = a - c; m[o + 3 * el] = b - d;
    } }
}
/// Luma DC levels -> values to drop into position 0 after AC dequantization.
pub fn dequant_luma_dc(m: &mut [i32; 16], qp: i32) {
    had4(m); let ls = DQ[qp as usize % 6][0] * 16; let q = qp / 6;
    for v in m.iter_mut() { *v = if q >= 6 { (*v * ls) << (q - 6) } else { (*v * ls + (1 << (5 - q))) >> (6 - q) } }
}
pub fn dequant_chroma_dc(m: [i32; 4], qp: i32) -> [i32; 4] {
    let k = DQ[qp as usize % 6][0]; had2(m).map(|v| ((v * k) << (qp / 6)) >> 1)
}
pub fn had2(m: [i32; 4]) -> [i32; 4] {
    let (a, b, c, d) = (m[0] + m[1], m[0] - m[1], m[2] + m[3], m[2] - m[3]); [a + c, b + d, a - c, b - d]
}

#[inline(always)]
pub fn residual16(s: &[u8], ss: usize, p: &[u8], sp: usize, c: &mut Soa) {
    for y in 0..16 {
        let (a, b) = (&s[y * ss..y * ss + 16], &p[y * sp..y * sp + 16]);
        let mut d = [0i16; 16]; for x in 0..16 { d[x] = a[x] as i16 - b[x] as i16 }
        for x in 0..4 { for b in 0..4 { c[(y & 3) * 4 + x][(y & 12) + b] = d[b * 4 + x] } }
    }
}
/// Two 8x8 chroma blocks into lanes 0..4 (U) and 4..8 (V).
#[inline(always)]
pub fn residual_uv(s: [&[u8]; 2], ss: usize, p: [&[u8]; 2], sp: usize, c: &mut Soa) {
    for k in 0..2 { for y in 0..8 {
        let (a, b) = (&s[k][y * ss..y * ss + 8], &p[k][y * sp..y * sp + 8]);
        for x in 0..8 { c[(y & 3) * 4 + (x & 3)][k * 4 + (y >> 2) * 2 + (x >> 2)] = a[x] as i16 - b[x] as i16 }
    } }
}
#[inline(always)]
pub fn add16(d: &mut [u8], sd: usize, p: &[u8], sp: usize, c: &Soa) {
    for y in 0..16 {
        let mut r = [0i16; 16];
        for x in 0..4 { for b in 0..4 { r[b * 4 + x] = c[(y & 3) * 4 + x][(y & 12) + b] } }
        let (o, p) = (&mut d[y * sd..y * sd + 16], &p[y * sp..y * sp + 16]);
        for x in 0..16 { o[x] = (p[x] as i16).wrapping_add(r[x]).clamp(0, 255) as u8 }
    }
}
#[inline(always)]
pub fn add_uv(d: &mut [u8], sd: usize, p: &[u8], sp: usize, c: &Soa, k: usize) {
    for y in 0..8 { for x in 0..8 {
        d[y * sd + x] = (p[y * sp + x] as i16).wrapping_add(c[(y & 3) * 4 + (x & 3)][k * 4 + (y >> 2) * 2 + (x >> 2)]).clamp(0, 255) as u8
    } }
}
#[inline(always)]
pub fn copy(d: &mut [u8], sd: usize, s: &[u8], ss: usize, w: usize, h: usize) {
    for y in 0..h { d[y * sd..y * sd + w].copy_from_slice(&s[y * ss..y * ss + w]) }
}

/// Single 4x4 block: residual -> levels (raster) -> reconstruction into `d`. Returns non-zero flag.
pub fn code4(s: &[u8], ss: usize, p: &[u8; 16], d: &mut [u8], sd: usize, qp: i32, dz: i32, lev: &mut [i16; 16]) -> bool {
    let mut c = [0i32; 16];
    for y in 0..4 { for x in 0..4 { c[y * 4 + x] = s[y * ss + x] as i32 - p[y * 4 + x] as i32 } }
    for (st, e) in [(4, 1), (1, 4)] { for i in 0..4 {
        let o = i * st; let (a, b, g, h) = (c[o] + c[o + 3 * e], c[o] - c[o + 3 * e], c[o + e] + c[o + 2 * e], c[o + e] - c[o + 2 * e]);
        c[o] = a + g; c[o + e] = 2 * b + h; c[o + 2 * e] = a - g; c[o + 3 * e] = b - 2 * h;
    } }
    let sh = 15 + qp / 6; let f = (dz << sh) >> 8; let mut any = 0;
    for i in 0..16 {
        let l = (c[i].abs() * MF[qp as usize % 6][cls(i)] + f) >> sh; any |= l;
        lev[i] = if c[i] < 0 { -l } else { l } as i16;
        c[i] = lev[i] as i32 * (DQ[qp as usize % 6][cls(i)] << (qp / 6));
    }
    if any == 0 { for y in 0..4 { d[y * sd..y * sd + 4].copy_from_slice(&p[y * 4..y * 4 + 4]) } return false; }
    for (st, e) in [(4, 1), (1, 4)] { for i in 0..4 {
        let o = i * st; let (z0, z1) = (c[o] + c[o + 2 * e], c[o] - c[o + 2 * e]);
        let (z2, z3) = ((c[o + e] >> 1) - c[o + 3 * e], c[o + e] + (c[o + 3 * e] >> 1));
        c[o] = z0 + z3; c[o + e] = z1 + z2; c[o + 2 * e] = z1 - z2; c[o + 3 * e] = z0 - z3;
    } }
    for y in 0..4 { for x in 0..4 { d[y * sd + x] = (p[y * 4 + x] as i32 + ((c[y * 4 + x] + 32) >> 6)).clamp(0, 255) as u8 } }
    true
}

/// 16 rows of 8 pixels -> 8 columns of 16, and back.
#[inline(always)]
pub fn load_cols(p: &[u8], st: usize, c: &mut [[u8; 16]; 8]) {
    let mut t = [[0u8; 8]; 16]; for y in 0..16 { t[y].copy_from_slice(&p[y * st..][..8]) }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `t` and `c` are 128-byte arrays; SSE2 is always present.
    unsafe {
        let r: [__m128i; 16] = std::array::from_fn(|i| _mm_loadl_epi64(t[i].as_ptr() as _));
        let a: [__m128i; 8] = std::array::from_fn(|i| _mm_unpacklo_epi8(r[i], r[i + 8]));
        let b: [__m128i; 8] = std::array::from_fn(|i| if i & 1 == 0 { _mm_unpacklo_epi8(a[i / 2], a[i / 2 + 4]) } else { _mm_unpackhi_epi8(a[i / 2], a[i / 2 + 4]) });
        // b[2i], b[2i+1]: columns 0-3 and 4-7 of rows i, i+4, i+8, i+12 (interleaved)
        let d: [__m128i; 4] = [_mm_unpacklo_epi8(b[0], b[4]), _mm_unpackhi_epi8(b[0], b[4]), _mm_unpacklo_epi8(b[1], b[5]), _mm_unpackhi_epi8(b[1], b[5])];
        let e: [__m128i; 4] = [_mm_unpacklo_epi8(b[2], b[6]), _mm_unpackhi_epi8(b[2], b[6]), _mm_unpacklo_epi8(b[3], b[7]), _mm_unpackhi_epi8(b[3], b[7])];
        for i in 0..4 { _mm_storeu_si128(c[2 * i].as_mut_ptr() as _, _mm_unpacklo_epi8(d[i], e[i])); _mm_storeu_si128(c[2 * i + 1].as_mut_ptr() as _, _mm_unpackhi_epi8(d[i], e[i])) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for y in 0..16 { for x in 0..8 { c[x][y] = t[y][x] } }
}
#[inline(always)]
pub fn store_cols(p: &mut [u8], st: usize, c: &[[u8; 16]; 8]) {
    let mut t = [[0u8; 8]; 16];
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as in `load_cols`.
    unsafe {
        let r: [__m128i; 8] = std::array::from_fn(|i| _mm_loadu_si128(c[i].as_ptr() as _));
        for h in 0..2 {
            let u = |a, b| if h == 0 { _mm_unpacklo_epi8(a, b) } else { _mm_unpackhi_epi8(a, b) };
            let (a, b, d, e) = (u(r[0], r[1]), u(r[2], r[3]), u(r[4], r[5]), u(r[6], r[7]));
            let (f, g, i, j) = (_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b), _mm_unpacklo_epi16(d, e), _mm_unpackhi_epi16(d, e));
            let o = [_mm_unpacklo_epi32(f, i), _mm_unpackhi_epi32(f, i), _mm_unpacklo_epi32(g, j), _mm_unpackhi_epi32(g, j)];
            for k in 0..4 { _mm_storeu_si128((t.as_mut_ptr() as *mut u8).add((h * 8 + k * 2) * 8) as _, o[k]) }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for y in 0..16 { for x in 0..8 { t[y][x] = c[x][y] } }
    for y in 0..16 { p[y * st..][..8].copy_from_slice(&t[y]) }
}

/// Bitmask of the non-zero entries.
#[inline(always)]
pub fn nonzero(z: &[i16; 16]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `z` is 32 bytes.
    unsafe { let (a, b) = (_mm_loadu_si128(z.as_ptr() as _), _mm_loadu_si128(z.as_ptr().add(8) as _));
        return !_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_packs_epi16(a, b), _mm_setzero_si128())) as u32 & 0xffff }
    #[cfg(not(target_arch = "x86_64"))]
    { let mut m = 0; for i in 0..16 { m |= ((z[i] != 0) as u32) << i } m }
}
