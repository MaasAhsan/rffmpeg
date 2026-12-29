//! Baseline JPEG decoder that writes 4:2:0 planes directly (no RGB round trip).
use crate::h264::Yuv;
use std::num::Wrapping;

struct Huff { fast: [u16; 1024], /// value << 16 | run << 8 | bits used, for short AC codes; 0 = take the slow path
    ac: [i32; 1024], maxcode: [i32; 18], off: [i32; 17], vals: Vec<u8> }
impl Huff {
    fn new(counts: &[u8], vals: &[u8]) -> Self {
        let mut h = Huff { fast: [0; 1024], ac: [0; 1024], maxcode: [-1; 18], off: [0; 17], vals: vals.to_vec() };
        let (mut code, mut k) = (0i32, 0i32);
        for l in 1..=16usize {
            let n = counts[l - 1] as i32; h.off[l] = k - code;
            for i in 0..n { if l <= 10 { let c = ((code + i) as usize) << (10 - l); for f in c..(c + (1 << (10 - l))).min(1024) { h.fast[f] = (l as u16) << 8 | vals[(k + i) as usize] as u16 } } }
            code += n; k += n; h.maxcode[l] = if n > 0 { code - 1 } else { -1 }; code <<= 1;
        }
        for i in 0..1024usize {
            let f = h.fast[i]; let (l, run, s) = ((f >> 8) as u32, (f >> 4 & 15) as i32, (f & 15) as u32);
            if f == 0 || s == 0 || l + s > 10 { continue }
            let v = (i >> (10 - l - s)) as i32 & ((1 << s) - 1); let v = if v < 1 << (s - 1) { v - (1 << s) + 1 } else { v };
            h.ac[i] = v << 16 | run << 8 | (l + s) as i32;
        }
        h
    }
}
/// `pad` counts the zero bits invented after the data ran out.
struct Rd<'a> { d: &'a [u8], p: usize, acc: u64, n: u32, pad: u32 }
impl Rd<'_> {
    #[inline(always)]
    fn fill(&mut self) {
        if let Some(b) = self.d.get(self.p..self.p + 8) {
            let w = u64::from_be_bytes(b.try_into().unwrap());
            // No 0xff among the next 8 bytes: take as many whole bytes as fit.
            if (!w).wrapping_sub(0x0101_0101_0101_0101) & w & 0x8080_8080_8080_8080 == 0 && self.n < 64 {
                let k = (64 - self.n) / 8; if k == 0 { return }
                self.acc |= (w & (!0u64 << (64 - 8 * k))) >> self.n; self.n += 8 * k; self.p += k as usize; return;
            }
        }
        while self.n <= 56 {
            let b = match self.d.get(self.p) { Some(&c) if c != 0xff => { self.p += 1; c } Some(_) if self.d.get(self.p + 1) == Some(&0) => { self.p += 2; 0xff } _ => { self.pad += 8; 0 } };
            self.acc |= (b as u64) << (56 - self.n); self.n += 8;
        }
    }
    /// Were more bits used than the image has?
    fn overrun(&self) -> bool { self.pad > self.n }
    #[inline(always)] fn drop(&mut self, n: u32) { self.acc <<= n; self.n -= n }
    #[inline(always)]
    fn sym(&mut self, h: &Huff) -> Result<u8, String> {
        let f = h.fast[(self.acc >> 54) as usize]; if f != 0 { self.drop((f >> 8) as u32); return Ok(f as u8) }
        for l in 11..=16 { let c = (self.acc >> (64 - l)) as i32; if c <= h.maxcode[l] { self.drop(l as u32); return h.vals.get((c + h.off[l]) as usize).copied().ok_or("bad JPEG code".into()) } }
        Err("corrupt JPEG data".into())
    }
    #[inline(always)]
    fn ext(&mut self, s: u32) -> i32 { if s == 0 { return 0 } let v = (self.acc >> (64 - s)) as i32; self.drop(s); if v < 1 << (s - 1) { v - (1 << s) + 1 } else { v } }
}

const ZIG: [u8; 64] = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63];

#[inline(always)]
fn idct1(v: [[i32; 8]; 8], sh: i32) -> [[i32; 8]; 8] {
    let mut o = [[0; 8]; 8]; let (r, sh) = (Wrapping(1 << (sh - 1)), sh as usize); const fn w(v: i32) -> Wrapping<i32> { Wrapping(v) } // damaged files may overflow; that is harmless
    for i in 0..8 {
        let s = |k: usize| w(v[k][i]);
        let z1 = (s(2) + s(6)) * w(4433); let t2 = z1 - s(6) * w(15137); let t3 = z1 + s(2) * w(6270);
        let (t0, t1) = ((s(0) + s(4)) << 13, (s(0) - s(4)) << 13);
        let (a0, a3, a1, a2) = (t0 + t3 + r, t0 - t3 + r, t1 + t2 + r, t1 - t2 + r);
        let (b0, b1, b2, b3) = (s(7), s(5), s(3), s(1));
        let (z1, z2, z3, z4) = (b0 + b3, b1 + b2, b0 + b2, b1 + b3); let z5 = (z3 + z4) * w(9633);
        let (z1, z2, z3, z4) = (-z1 * w(7373), -z2 * w(20995), z5 - z3 * w(16069), z5 - z4 * w(3196));
        let (c0, c1, c2, c3) = (b0 * w(2446) + z1 + z3, b1 * w(16819) + z2 + z4, b2 * w(25172) + z2 + z3, b3 * w(12299) + z1 + z4);
        o[0][i] = ((a0 + c3) >> sh).0; o[7][i] = ((a0 - c3) >> sh).0; o[1][i] = ((a1 + c2) >> sh).0; o[6][i] = ((a1 - c2) >> sh).0;
        o[2][i] = ((a2 + c1) >> sh).0; o[5][i] = ((a2 - c1) >> sh).0; o[3][i] = ((a3 + c0) >> sh).0; o[4][i] = ((a3 - c0) >> sh).0;
    }
    o
}
#[inline(always)]
fn transpose(v: [[i32; 8]; 8]) -> [[i32; 8]; 8] {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: loads and stores cover exactly the 8x8 arrays; AVX2 is part of the build target.
    unsafe {
        use std::arch::x86_64::*;
        let r: [__m256i; 8] = std::array::from_fn(|i| _mm256_loadu_si256(v[i].as_ptr() as _)); let mut o = [[0i32; 8]; 8];
        let a: [__m256i; 8] = std::array::from_fn(|i| { let k = i & 6; if i & 1 == 0 { _mm256_unpacklo_epi32(r[k], r[k + 1]) } else { _mm256_unpackhi_epi32(r[k], r[k + 1]) } });
        for h in 0..2 { for q in 0..2 {
            let u = |x, y| if q == 0 { _mm256_unpacklo_epi64(x, y) } else { _mm256_unpackhi_epi64(x, y) };
            let (t, b) = (u(a[h], a[h + 2]), u(a[h + 4], a[h + 6])); let n = h * 2 + q;
            _mm256_storeu_si256(o[n].as_mut_ptr() as _, _mm256_permute2x128_si256(t, b, 0x20)); _mm256_storeu_si256(o[n + 4].as_mut_ptr() as _, _mm256_permute2x128_si256(t, b, 0x31));
        } }
        return o;
    }
    #[cfg(not(target_arch = "x86_64"))]
    { let mut o = [[0; 8]; 8]; for i in 0..8 { for j in 0..8 { o[i][j] = v[j][i] } } o }
}

struct Comp { id: u8, h: usize, v: usize, q: usize, dc: usize, ac: usize, st: usize, px: Vec<u8>, pred: i32 }

/// Decode into limited-range (or untouched, if `keep_range`) 4:2:0. Returns the picture and its true size.
pub fn decode(d: &[u8], keep_range: bool) -> Result<(Yuv, usize, usize), String> {
    let mut q = [[0i32; 64]; 4]; let mut hd: [Option<Huff>; 4] = Default::default(); let mut ha: [Option<Huff>; 4] = Default::default();
    let mut comps: Vec<Comp> = vec![]; let (mut w, mut h, mut ri) = (0, 0, 0usize); let mut p = 2; let mut adobe = None;
    if d.get(..2) != Some(&[0xff, 0xd8]) { return Err("input is not a JPEG".into()) }
    loop {
        while d.get(p) == Some(&0xff) && d.get(p + 1) == Some(&0xff) { p += 1 }
        let hdr = d.get(p..p + 4).ok_or("truncated JPEG")?; if hdr[0] != 0xff { return Err("bad JPEG marker".into()) }
        let len = (hdr[2] as usize) << 8 | hdr[3] as usize; let s = d.get(p + 4..p + 2 + len).ok_or("truncated JPEG")?; let mk = hdr[1]; p += 2 + len;
        let short = || "truncated JPEG segment".to_string();
        match mk {
            0xdb => { let mut s = s; while !s.is_empty() { let (pq, t) = (s[0] >> 4, (s[0] & 3) as usize); let n = if pq > 0 { 128 } else { 64 }; let b = s.get(1..1 + n).ok_or_else(short)?;
                for i in 0..64 { q[t][ZIG[i] as usize] = if pq > 0 { (b[2 * i] as i32) << 8 | b[2 * i + 1] as i32 } else { b[i] as i32 } } s = &s[1 + n..] } }
            0xc4 => { let mut s = s; while !s.is_empty() { let c = s.get(1..17).ok_or_else(short)?; let n = c.iter().map(|&v| v as usize).sum::<usize>(); let v = s.get(17..17 + n).ok_or_else(short)?;
                let t = Huff::new(c, v); if s[0] >> 4 == 0 { hd[(s[0] & 3) as usize] = Some(t) } else { ha[(s[0] & 3) as usize] = Some(t) } s = &s[17 + n..] } }
            0xc0 | 0xc1 => {
                if s.len() < 6 || s.len() < 6 + 3 * s[5] as usize { return Err(short()) } if s[0] != 8 { return Err("only 8-bit JPEG is supported".into()) }
                h = (s[1] as usize) << 8 | s[2] as usize; w = (s[3] as usize) << 8 | s[4] as usize; if w == 0 || h == 0 { return Err("empty JPEG".into()) } if w > 16384 || h > 16384 { return Err(format!("{w}x{h} JPEG is too large")) }
                if s[5] != 1 && s[5] != 3 { return Err("only grayscale and YCbCr JPEG are supported".into()) }
                comps = s[6..].chunks(3).take(s[5] as usize).map(|c| Comp { id: c[0], h: (c[1] >> 4) as usize, v: (c[1] & 15) as usize, q: (c[2] & 3) as usize, dc: 0, ac: 0, st: 0, px: vec![], pred: 0 }).collect();
                if comps.iter().any(|c| !(1..=4).contains(&c.h) || !(1..=4).contains(&c.v)) { return Err("bad JPEG sampling".into()) }
            }
            0xc2..=0xcf if mk != 0xc8 && mk != 0xcc => return Err("progressive/lossless JPEG is not supported".into()),
            0xdd => ri = s.get(..2).map(|b| (b[0] as usize) << 8 | b[1] as usize).ok_or_else(short)?,
            0xda => {
                if comps.is_empty() || s.is_empty() || s[0] as usize != comps.len() || s.len() < 1 + 2 * comps.len() { return Err("unsupported JPEG scan layout".into()) }
                for c in s[1..].chunks(2).take(comps.len()) { let k = comps.iter_mut().find(|k| k.id == c[0]).ok_or("bad JPEG scan")?; k.dc = (c[1] >> 4 & 3) as usize; k.ac = (c[1] & 3) as usize }
                break;
            }
            0xee if s.starts_with(b"Adobe") && s.len() >= 12 => adobe = Some(s[11]),
            0xd9 => return Err("JPEG without image data".into()), _ => {}
        }
    }
    if comps.len() == 3 && (adobe == Some(0) || (adobe.is_none() && [comps[0].id, comps[1].id, comps[2].id] == *b"RGB")) { return Err("RGB-coded JPEG is not supported".into()) }
    if comps.len() == 1 { comps[0].h = 1; comps[0].v = 1 }
    let (hm, vm) = (comps.iter().map(|c| c.h).max().unwrap(), comps.iter().map(|c| c.v).max().unwrap());
    let (mw, mh) = (w.div_ceil(8 * hm), h.div_ceil(8 * vm));
    for c in &mut comps { c.st = mw * c.h * 8; c.px = vec![0; c.st * mh * c.v * 8] }
    // 256-entry range maps: full range -> limited range
    let map = |c: bool| -> [u8; 256] { std::array::from_fn(|i| if keep_range { i as u8 } else if c { (128. + (i as f32 - 128.) * 224. / 255.).round() as u8 } else { (16. + i as f32 * 219. / 255.).round() as u8 }) };
    let maps = [map(false), map(true)];
    let mut r = Rd { d, p, acc: 0, n: 0, pad: 0 };
    for i in 0..mw * mh {
        if i % 64 == 0 && r.overrun() { return Err("the image data is cut short".into()) }
        if ri > 0 && i > 0 && i % ri == 0 {
            if r.overrun() { return Err("the image data is cut short".into()) }
            while r.p + 1 < d.len() && !(d[r.p] == 0xff && (0xd0..=0xd7).contains(&d[r.p + 1])) { r.p += 1 }
            r.p += 2; r.acc = 0; r.n = 0; r.pad = 0; for c in &mut comps { c.pred = 0 }
        }
        for (ci, c) in comps.iter_mut().enumerate() {
            let (dc, ac) = (hd[c.dc].as_ref().ok_or("missing JPEG table")?, ha[c.ac].as_ref().ok_or("missing JPEG table")?); let qt = &q[c.q]; let lut = &maps[(ci > 0) as usize];
            for by in 0..c.v { for bx in 0..c.h {
                let mut b = [[0i32; 8]; 8]; r.fill(); let s = r.sym(dc)?; if s > 11 { return Err("corrupt JPEG data".into()) } c.pred = c.pred.wrapping_add(r.ext(s as u32));
                b[0][0] = c.pred.wrapping_mul(qt[0]); let mut k = 1; let mut any = false;
                while k < 64 { if r.n < 32 { r.fill() }
                    let f = ac.ac[(r.acc >> 54) as usize];
                    if f != 0 { r.drop(f as u32 & 255); k += (f >> 8 & 15) as usize; if k > 63 { return Err("corrupt JPEG data".into()) } let z = ZIG[k] as usize; b[z >> 3][z & 7] = (f >> 16).wrapping_mul(qt[z]); any = true; k += 1; continue }
                    let v = r.sym(ac)?; let (run, s) = ((v >> 4) as usize, (v & 15) as u32);
                    if s == 0 { if run < 15 { break } k += 16; continue }
                    k += run; if k > 63 { return Err("corrupt JPEG data".into()) } let z = ZIG[k] as usize; b[z >> 3][z & 7] = r.ext(s).wrapping_mul(qt[z]); any = true; k += 1 }
                let o = ((i / mw) * c.v + by) * 8 * c.st + ((i % mw) * c.h + bx) * 8;
                if !any { let v = lut[(((b[0][0] + 4) >> 3) + 128).clamp(0, 255) as usize]; for y in 0..8 { c.px[o + y * c.st..][..8].fill(v) } continue }
                let t = transpose(idct1(transpose(idct1(b, 11)), 18));
                for y in 0..8 { let d = &mut c.px[o + y * c.st..][..8]; for x in 0..8 { d[x] = lut[(t[y][x] + 128).clamp(0, 255) as usize] } }
            } }
        }
    }
    if r.overrun() { return Err("the image data is cut short".into()) }
    let mut out = Yuv::new(w, h);
    fit(&comps[0], hm, vm, 1, w, h, &mut out.y, out.w, out.h);
    if comps.len() == 3 { fit(&comps[1], hm, vm, 2, w, h, &mut out.u, out.w / 2, out.h / 2); fit(&comps[2], hm, vm, 2, w, h, &mut out.v, out.w / 2, out.h / 2) }
    Ok((out, w, h))
}

/// Copy a component into a plane subsampled by `sub`, averaging when it has more detail, repeating edges.
fn fit(c: &Comp, hm: usize, vm: usize, sub: usize, w: usize, h: usize, d: &mut [u8], dw: usize, dh: usize) {
    let (cw, ch) = (((w * c.h).div_ceil(hm)).max(1), ((h * c.v).div_ceil(vm)).max(1));
    if c.h * sub == hm && c.v * sub == vm {
        for y in 0..dh { let s = &c.px[y.min(ch - 1) * c.st..][..c.st]; let o = &mut d[y * dw..][..dw]; let n = cw.min(dw); o[..n].copy_from_slice(&s[..n]); let e = s[n - 1]; o[n..].fill(e) }
        return;
    }
    for y in 0..dh { for x in 0..dw {
        let (x0, x1) = (x * sub * c.h / hm, ((x + 1) * sub * c.h).div_ceil(hm)); let (y0, y1) = (y * sub * c.v / vm, ((y + 1) * sub * c.v).div_ceil(vm));
        let (mut s, mut n) = (0u32, 0u32); for yy in y0..y1 { for xx in x0..x1 { s += c.px[yy.min(ch - 1) * c.st + xx.min(cw - 1)] as u32; n += 1 } }
        d[y * dw + x] = ((s + n / 2) / n) as u8;
    } }
}
