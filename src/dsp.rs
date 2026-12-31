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

/// Weighted mean of two predictions, into the first. `w`: weight of the second in 1/64.
#[inline(always)]
pub fn blend(w: i32, d: &mut [u8], sd: usize, s: &[u8], ss: usize, n: usize, h: usize) {
    if w != 32 { let (a, b) = (64 - w as i16, w as i16); for y in 0..h { for (d, s) in d[y * sd..y * sd + n].iter_mut().zip(&s[y * ss..y * ss + n]) { *d = ((*d as i16 * a + *s as i16 * b + 32) >> 6).clamp(0, 255) as u8 } } return }
    for y in 0..h { for (d, s) in d[y * sd..y * sd + n].iter_mut().zip(&s[y * ss..y * ss + n]) { *d = ((*d as u16 + *s as u16 + 1) >> 1) as u8 } }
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

// ---- 8x8 transform: a macroblock is kept as 16 rows of 16, so one row holds a line of two 8x8 blocks ----
/// Frame scan: position in the scan -> row * 8 + column of the (transposed) coefficients that `fdct8` leaves.
pub const ZZ8: [u8; 64] = { let z: [u8; 64] = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63];
    let mut o = [0; 64]; let mut i = 0; while i < 64 { o[i] = (z[i] & 7) << 3 | z[i] >> 3; i += 1 } o };
const MF8: [[i32; 6]; 6] = [[13107, 11428, 20972, 12222, 16777, 15481], [11916, 10826, 19174, 11058, 14980, 14290], [10082, 8943, 15978, 9675, 12710, 11985], [9362, 8228, 14913, 8931, 11984, 11259], [8192, 7346, 13159, 7740, 10486, 9777], [7282, 6428, 11570, 6830, 9118, 8640]];
const DQ8: [[i32; 6]; 6] = [[20, 18, 32, 19, 25, 24], [22, 19, 35, 21, 28, 26], [26, 23, 42, 24, 33, 31], [28, 25, 45, 26, 35, 33], [32, 28, 51, 30, 40, 38], [36, 32, 58, 34, 46, 43]];
/// Expand the six values per qp % 6 to four row patterns.
const fn spread(t: [[i32; 6]; 6]) -> [[[i16; 16]; 4]; 6] {
    const C: [usize; 16] = [0, 3, 4, 3, 3, 1, 5, 1, 4, 5, 2, 5, 3, 1, 5, 1]; let mut o = [[[0; 16]; 4]; 6];
    let mut q = 0; while q < 6 { let mut y = 0; while y < 4 { let mut x = 0; while x < 16 { o[q][y][x] = t[q][C[y * 4 + (x & 3)]] as i16; x += 1 } y += 1 } q += 1 } o
}
static MF8R: [[[i16; 16]; 4]; 6] = spread(MF8); static DQ8R: [[[i16; 16]; 4]; 6] = spread(DQ8);

#[inline(always)]
pub fn residual8(s: &[u8], ss: usize, p: &[u8], sp: usize, c: &mut Soa) {
    for y in 0..16 { let (a, b) = (&s[y * ss..y * ss + 16], &p[y * sp..y * sp + 16]); for x in 0..16 { c[y][x] = a[x] as i16 - b[x] as i16 } }
}
/// Transpose both 8x8 blocks of eight rows.
#[inline(always)]
fn transpose8(r: &mut [[i16; 16]; 8]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: rows are 32 bytes; AVX2 is part of the build target and checked at start-up.
    unsafe {
        let v: [__m256i; 8] = std::array::from_fn(|i| _mm256_loadu_si256(r[i].as_ptr() as _));
        let a: [__m256i; 8] = std::array::from_fn(|i| { let k = i / 2; if i & 1 == 0 { _mm256_unpacklo_epi16(v[k], v[k + 4]) } else { _mm256_unpackhi_epi16(v[k], v[k + 4]) } });
        let b: [__m256i; 8] = std::array::from_fn(|i| { let k = i / 2; if i & 1 == 0 { _mm256_unpacklo_epi16(a[k], a[k + 4]) } else { _mm256_unpackhi_epi16(a[k], a[k + 4]) } });
        for i in 0..8 { let k = i / 2; _mm256_storeu_si256(r[i].as_mut_ptr() as _, if i & 1 == 0 { _mm256_unpacklo_epi16(b[k], b[k + 4]) } else { _mm256_unpackhi_epi16(b[k], b[k + 4]) }) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    { let t = *r; for y in 0..8 { for x in 0..8 { r[y][x] = t[x][y]; r[y][x + 8] = t[x][y + 8] } } }
}
#[inline(always)]
fn lanes<const N: usize>(f: impl Fn(usize) -> i16) -> [i16; N] { let mut o = [0; N]; for i in 0..N { o[i] = f(i) } o }
#[inline(always)]
fn fwd8<const N: usize>(r: &mut [[i16; N]; 8]) {
    let x = *r; let add = |i: usize, j: usize| lanes::<N>(|k| x[i][k] + x[j][k]); let sub = |i: usize, j: usize| lanes::<N>(|k| x[i][k] - x[j][k]);
    let (s07, s16, s25, s34) = (add(0, 7), add(1, 6), add(2, 5), add(3, 4)); let (d07, d16, d25, d34) = (sub(0, 7), sub(1, 6), sub(2, 5), sub(3, 4));
    let a0 = lanes::<N>(|k| s07[k] + s34[k]); let a1 = lanes::<N>(|k| s16[k] + s25[k]); let a2 = lanes::<N>(|k| s07[k] - s34[k]); let a3 = lanes::<N>(|k| s16[k] - s25[k]);
    let a4 = lanes::<N>(|k| d16[k] + d25[k] + d07[k] + (d07[k] >> 1)); let a5 = lanes::<N>(|k| d07[k] - d34[k] - d25[k] - (d25[k] >> 1));
    let a6 = lanes::<N>(|k| d07[k] + d34[k] - d16[k] - (d16[k] >> 1)); let a7 = lanes::<N>(|k| d16[k] - d25[k] + d34[k] + (d34[k] >> 1));
    *r = [lanes::<N>(|k| a0[k] + a1[k]), lanes::<N>(|k| a4[k] + (a7[k] >> 2)), lanes::<N>(|k| a2[k] + (a3[k] >> 1)), lanes::<N>(|k| a5[k] + (a6[k] >> 2)),
        lanes::<N>(|k| a0[k] - a1[k]), lanes::<N>(|k| a6[k] - (a5[k] >> 2)), lanes::<N>(|k| (a2[k] >> 1) - a3[k]), lanes::<N>(|k| (a4[k] >> 2) - a7[k])];
}
#[inline(always)]
fn inv8<const N: usize>(r: &mut [[i16; N]; 8]) {
    let x = *r; let p = |a: i16, b: i16| a.wrapping_add(b); let m = |a: i16, b: i16| a.wrapping_sub(b);
    let a0 = lanes::<N>(|k| p(x[0][k], x[4][k])); let a4 = lanes::<N>(|k| m(x[0][k], x[4][k])); let a2 = lanes::<N>(|k| m(x[2][k] >> 1, x[6][k])); let a6 = lanes::<N>(|k| p(x[2][k], x[6][k] >> 1));
    let b0 = lanes::<N>(|k| p(a0[k], a6[k])); let b2 = lanes::<N>(|k| p(a4[k], a2[k])); let b4 = lanes::<N>(|k| m(a4[k], a2[k])); let b6 = lanes::<N>(|k| m(a0[k], a6[k]));
    let a1 = lanes::<N>(|k| m(m(m(x[5][k], x[3][k]), x[7][k]), x[7][k] >> 1)); let a3 = lanes::<N>(|k| m(m(p(x[1][k], x[7][k]), x[3][k]), x[3][k] >> 1));
    let a5 = lanes::<N>(|k| p(p(m(x[7][k], x[1][k]), x[5][k]), x[5][k] >> 1)); let a7 = lanes::<N>(|k| p(p(p(x[3][k], x[5][k]), x[1][k]), x[1][k] >> 1));
    let b1 = lanes::<N>(|k| p(a7[k] >> 2, a1[k])); let b3 = lanes::<N>(|k| p(a3[k], a5[k] >> 2)); let b5 = lanes::<N>(|k| m(a3[k] >> 2, a5[k])); let b7 = lanes::<N>(|k| m(a7[k], a1[k] >> 2));
    *r = [lanes::<N>(|k| p(b0[k], b7[k])), lanes::<N>(|k| p(b2[k], b5[k])), lanes::<N>(|k| p(b4[k], b3[k])), lanes::<N>(|k| p(b6[k], b1[k])),
        lanes::<N>(|k| m(b6[k], b1[k])), lanes::<N>(|k| m(b4[k], b3[k])), lanes::<N>(|k| m(b2[k], b5[k])), lanes::<N>(|k| m(b0[k], b7[k]))];
}
#[inline(always)]
fn halves(c: &mut Soa) -> impl Iterator<Item = &mut [[i16; 16]; 8]> { c.chunks_exact_mut(8).map(|r| r.try_into().unwrap()) }
pub fn fdct8(c: &mut Soa) { for r in halves(c) { fwd8(r); transpose8(r); fwd8(r) } }
/// Inverse transform including the final (x + 32) >> 6.
pub fn idct8(c: &mut Soa) { for r in halves(c) { inv8(r); transpose8(r); inv8(r); for l in r { for v in l { *v = v.wrapping_add(32) >> 6 } } } }
/// 8x8-Hadamard cost of a residual, on the same scale as `satd`.
pub fn sa8d(c: &Soa) -> u32 {
    let mut c = *c; let mut s = 0u32;
    #[inline(always)] fn had(r: &mut [[i16; 16]; 8]) { for d in [4, 2, 1] { for i in 0..8 { if i & d == 0 { let (a, b) = (r[i], r[i + d]); r[i] = each(|k| a[k] + b[k]); r[i + d] = each(|k| a[k] - b[k]) } } } }
    for r in halves(&mut c) { had(r); transpose8(r); had(r); for l in r { s += l.iter().map(|v| v.unsigned_abs() as u32).sum::<u32>() } }
    (s + 2) >> 2
}
/// As `quant`, for 8x8 blocks: bit b of the results stands for 8x8 block b.
pub fn quant8(c: &mut Soa, qp: i32, dz: i32) -> (u32, u32) {
    let sh = 16 + qp / 6; let f = (dz << sh) >> 8; let m = &MF8R[qp as usize % 6]; let (mut any, mut two) = (0, 0);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: every row is 32 bytes; AVX2 is part of the build target and checked at start-up.
    unsafe {
        let one = _mm256_set1_epi16(1); let (vf, vs) = (_mm256_set1_epi32(f), _mm_cvtsi32_si128(sh)); let bits = |v: __m256i| { let m = _mm256_movemask_epi8(v) as u32; (m & 0xffff != 0) as u32 | ((m >> 16 != 0) as u32) << 1 };
        for h in 0..2 {
            let (mut a1, mut a2) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for y in 0..8 {
                let v = _mm256_loadu_si256(c[h * 8 + y].as_ptr() as _); let a = _mm256_abs_epi16(v); let k = _mm256_loadu_si256(m[y & 3].as_ptr() as _);
                let (lo, hi) = (_mm256_mullo_epi16(a, k), _mm256_mulhi_epu16(a, k)); let q = |x| _mm256_srl_epi32(_mm256_add_epi32(x, vf), vs);
                let r = _mm256_packs_epi32(q(_mm256_unpacklo_epi16(lo, hi)), q(_mm256_unpackhi_epi16(lo, hi)));
                a1 = _mm256_or_si256(a1, r); a2 = _mm256_or_si256(a2, _mm256_cmpgt_epi16(r, one));
                _mm256_storeu_si256(c[h * 8 + y].as_mut_ptr() as _, _mm256_sign_epi16(r, v));
            }
            any |= bits(_mm256_cmpgt_epi16(a1, _mm256_setzero_si256())) << (h * 2); two |= bits(a2) << (h * 2);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for y in 0..16 { for x in 0..16 { let v = c[y][x] as i32; let l = (v.abs() * m[y & 3][x] as i32 + f) >> sh; c[y][x] = if v < 0 { -l } else { l } as i16; let b = (y >> 3) * 2 + (x >> 3); any |= ((l != 0) as u32) << b; two |= ((l > 1) as u32) << b } }
    (any, two)
}
#[inline(always)]
pub fn dequant8(c: &mut Soa, qp: i32) {
    let (d, k) = (&DQ8R[qp as usize % 6], qp / 6);
    for y in 0..16 { let d = &d[y & 3]; let r = &mut c[y];
        if k >= 2 { for x in 0..16 { r[x] = r[x].wrapping_mul(d[x] << (k - 2)) } } else { for x in 0..16 { r[x] = ((r[x] as i32 * d[x] as i32 + (1 << (1 - k))) >> (2 - k)) as i16 } } }
}
#[inline(always)]
pub fn add8(d: &mut [u8], sd: usize, p: &[u8], sp: usize, c: &Soa) {
    for y in 0..16 { let (o, p) = (&mut d[y * sd..y * sd + 16], &p[y * sp..y * sp + 16]); for x in 0..16 { o[x] = (p[x] as i16).wrapping_add(c[y][x]).clamp(0, 255) as u8 } }
}

/// Single 8x8 block: cost of a prediction, on the same scale as `satd`.
#[inline(always)]
pub fn sa8d1(s: &[u8], ss: usize, p: &[u8; 64]) -> u32 {
    let mut c = [[0i16; 8]; 8]; for y in 0..8 { let a = &s[y * ss..y * ss + 8]; for x in 0..8 { c[y][x] = a[x] as i16 - p[y * 8 + x] as i16 } }
    wht(&mut c); flip8(&mut c); wht(&mut c); (c.iter().map(mag).sum::<u32>() + 2) >> 2
}
/// Single 8x8 block: residual -> levels -> reconstruction into `d`. Levels go to `lev` at row `ly`, column `lx`.
pub fn code8(s: &[u8], ss: usize, p: &[u8; 64], d: &mut [u8], sd: usize, qp: i32, dz: i32, lev: &mut Soa, lx: usize, ly: usize) -> bool {
    let mut c = [[0i16; 8]; 8];
    for y in 0..8 { let a = &s[y * ss..y * ss + 8]; for x in 0..8 { c[y][x] = a[x] as i16 - p[y * 8 + x] as i16 } }
    fwd8(&mut c); flip8(&mut c); fwd8(&mut c);
    let sh = 16 + qp / 6; let f = (dz << sh) >> 8; let m = &MF8R[qp as usize % 6]; let any;
    #[cfg(target_arch = "x86_64")]
    // SAFETY: two 16-byte rows per load; AVX2 is part of the build target and checked at start-up.
    unsafe {
        let (vf, vs) = (_mm256_set1_epi32(f), _mm_cvtsi32_si128(sh)); let mut o = _mm256_setzero_si256();
        for y in 0..4 {
            let at = c.as_mut_ptr().add(2 * y) as *mut __m256i; let v = _mm256_loadu_si256(at); let a = _mm256_abs_epi16(v);
            let r = |i: usize| _mm_loadu_si128(m[i & 3].as_ptr() as _); let k = _mm256_set_m128i(r(2 * y + 1), r(2 * y));
            let (lo, hi) = (_mm256_mullo_epi16(a, k), _mm256_mulhi_epu16(a, k)); let q = |x| _mm256_srl_epi32(_mm256_add_epi32(x, vf), vs);
            let r = _mm256_packs_epi32(q(_mm256_unpacklo_epi16(lo, hi)), q(_mm256_unpackhi_epi16(lo, hi)));
            o = _mm256_or_si256(o, r); _mm256_storeu_si256(at, _mm256_sign_epi16(r, v));
        }
        any = _mm256_testz_si256(o, o) == 0;
    }
    #[cfg(not(target_arch = "x86_64"))]
    { let mut o = 0; for y in 0..8 { for x in 0..8 { let v = c[y][x] as i32; let l = (v.abs() * m[y & 3][x] as i32 + f) >> sh; o |= l; c[y][x] = if v < 0 { -l } else { l } as i16 } } any = o != 0 }
    for y in 0..8 { lev[ly + y][lx..lx + 8].copy_from_slice(&c[y]) }
    if !any { for y in 0..8 { d[y * sd..y * sd + 8].copy_from_slice(&p[y * 8..y * 8 + 8]) } return false }
    let (q, k) = (&DQ8R[qp as usize % 6], qp / 6);
    for y in 0..8 { let r = &mut c[y]; if k >= 2 { for x in 0..8 { r[x] = r[x].wrapping_mul(q[y & 3][x] << (k - 2)) } } else { for x in 0..8 { r[x] = ((r[x] as i32 * q[y & 3][x] as i32 + (1 << (1 - k))) >> (2 - k)) as i16 } } }
    inv8(&mut c); flip8(&mut c); inv8(&mut c);
    for y in 0..8 { let (o, p) = (&mut d[y * sd..y * sd + 8], &p[y * 8..y * 8 + 8]); for x in 0..8 { o[x] = (p[x] as i16).wrapping_add(c[y][x].wrapping_add(32) >> 6).clamp(0, 255) as u8 } }
    true
}

/// Number of non-zero levels and sum of magnitudes.
pub fn weigh(c: &Soa) -> (u32, u32) {
    let mut n = [0u16; 16]; let mut s = [0u32; 16];
    for r in c { for i in 0..16 { let a = r[i].unsigned_abs(); n[i] += (a != 0) as u16; s[i] += a as u32 } }
    (n.iter().map(|&v| v as u32).sum(), s.iter().sum())
}
/// `weigh` for each 8x8 block of the luma levels; `t8`: they come from the 8x8 transform.
pub fn weigh8(c: &Soa, t8: bool) -> [(u32, u32); 4] {
    let mut n = [[0u16; 16]; 2]; let mut s = [[0u16; 16]; 2];
    for (y, r) in c.iter().enumerate() { let h = t8 as usize & y >> 3; for i in 0..16 { let a = r[i].unsigned_abs(); n[h][i] += (a != 0) as u16; s[h][i] = s[h][i].saturating_add(a) } }
    std::array::from_fn(|b| { let mut o = (0, 0); for i in 0..16 { let (h, k) = if t8 { (b >> 1, i >> 3) } else { (0, (i >> 3) * 2 + (i >> 1 & 1)) }; if k == if t8 { b & 1 } else { b } { o.0 += n[h][i] as u32; o.1 += s[h][i] as u32 } } o })
}
/// Squared error.
#[inline(always)]
pub fn ssd(a: &[u8], sa: usize, b: &[u8], sb: usize, w: usize, h: usize) -> u32 {
    assert!(a.len() >= sa * (h - 1) + w && b.len() >= sb * (h - 1) + w);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: bounds asserted above (w is 16 or 8); AVX2 is part of the build target and checked at start-up.
    unsafe {
        let mut s = _mm256_setzero_si256();
        for y in 0..h { let ld = |p: *const u8| _mm256_cvtepu8_epi16(if w == 16 { _mm_loadu_si128(p as _) } else { _mm_loadl_epi64(p as _) });
            let d = _mm256_sub_epi16(ld(a.as_ptr().add(y * sa)), ld(b.as_ptr().add(y * sb))); s = _mm256_add_epi32(s, _mm256_madd_epi16(d, d)) }
        let t: [u32; 8] = std::mem::transmute(s); return t.iter().sum();
    }
    #[cfg(not(target_arch = "x86_64"))]
    { let mut s = 0; for y in 0..h { for x in 0..w { let d = a[y * sa + x] as i32 - b[y * sb + x] as i32; s += (d * d) as u32 } } s }
}

#[inline(always)]
fn flip8(c: &mut [[i16; 8]; 8]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: rows are 16 bytes; SSE2 is always present.
    unsafe {
        let mut v: [__m128i; 8] = std::array::from_fn(|i| _mm_loadu_si128(c[i].as_ptr() as _));
        for _ in 0..3 { let t = v; for i in 0..8 { let k = i / 2; v[i] = if i & 1 == 0 { _mm_unpacklo_epi16(t[k], t[k + 4]) } else { _mm_unpackhi_epi16(t[k], t[k + 4]) } } }
        for i in 0..8 { _mm_storeu_si128(c[i].as_mut_ptr() as _, v[i]) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    { let t = *c; for y in 0..8 { for x in 0..8 { c[y][x] = t[x][y] } } }
}
#[inline(always)]
fn wht(c: &mut [[i16; 8]; 8]) { for d in [4, 2, 1] { for i in 0..8 { if i & d == 0 { let (a, b) = (c[i], c[i + d]); for k in 0..8 { c[i][k] = a[k] + b[k]; c[i + d][k] = a[k] - b[k] } } } } }
#[inline(always)]
fn mag(r: &[i16; 8]) -> u32 { r.iter().map(|v| v.unsigned_abs() as u32).sum() }
/// Costs of the vertical, horizontal and flat predictions from one transform of the source block.
pub fn sa8d_x3(s: &[u8], ss: usize, t: &[i32; 8], l: &[i32; 8], dc: i32) -> [u32; 3] {
    let mut c = [[0i16; 8]; 8]; for y in 0..8 { let a = &s[y * ss..y * ss + 8]; for x in 0..8 { c[y][x] = a[x] as i16 } }
    wht(&mut c); flip8(&mut c); wht(&mut c); // now c[horizontal][vertical]
    let one = |e: &[i32; 8]| { let mut v: [i16; 8] = std::array::from_fn(|i| e[i] as i16); for d in [4, 2, 1] { for i in 0..8 { if i & d == 0 { let (a, b) = (v[i], v[i + d]); v[i] = a + b; v[i + d] = a - b } } } v.map(|x| x * 8) };
    let all: u32 = c.iter().map(mag).sum(); let col: [i16; 8] = std::array::from_fn(|i| c[i][0]);
    let (t, l) = (one(t), one(l)); let dif = |a: &[i16; 8], b: &[i16; 8]| mag(&std::array::from_fn(|i| a[i] - b[i]));
    [all - mag(&col) + dif(&col, &t), all - mag(&c[0]) + dif(&c[0], &l), all - c[0][0].unsigned_abs() as u32 + (c[0][0] as i32 - 64 * dc).unsigned_abs()].map(|v| (v + 2) >> 2)
}
