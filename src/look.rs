//! Look-ahead on half-size pictures: where does each block go next, and how much of the coming video is built on it?
//! Blocks that many later frames copy from are worth more bits now.
use crate::dsp::{sad, satd};
use crate::h264::{fade_table, Fade, Plan, Yuv};

const P: usize = 16; // border of the half-size picture
/// Half-size picture with, for each macroblock, the cost of coding it alone and from the previous frame.
pub struct Low { bw: usize, bh: usize, st: usize, y: Vec<u8>, intra: Vec<u32>, inter: Vec<u32>, mv: Vec<[i16; 2]>, /// Mean and spread of the three planes.
    tone: [(f32, f32); 3] }

impl Low {
    pub fn new(s: &Yuv) -> Low {
        let (w, h) = (s.w / 2, s.h / 2); let st = w + 2 * P; let (bw, bh) = (s.w / 16, s.h / 16); let mut y = vec![0u8; st * (h + 2 * P)];
        for r in 0..h {
            let (a, b) = s.y[2 * r * s.w..][..2 * s.w].split_at(s.w); let d = &mut y[(r + P) * st..][..st];
            for ((d, a), b) in d[P..P + w].iter_mut().zip(a.chunks_exact(2)).zip(b.chunks_exact(2)) { *d = ((a[0] as u16 + a[1] as u16 + b[0] as u16 + b[1] as u16 + 2) >> 2) as u8 }
            let (l, e) = (d[P], d[P + w - 1]); d[..P].fill(l); d[P + w..].fill(e);
        }
        for r in 0..P { y.copy_within(P * st..(P + 1) * st, r * st); y.copy_within((P + h - 1) * st..(P + h) * st, (P + h + r) * st) }
        let mut intra = Vec::with_capacity(bw * bh);
        for by in 0..bh { for bx in 0..bw {
            let o = (by * 8 + P) * st + bx * 8 + P; let b = &y[o..]; let mut q = [0u8; 64]; let mut best = u32::MAX;
            let (mut t, mut l) = ([0u8; 8], [0u8; 8]); t.copy_from_slice(&y[o - st..o - st + 8]); for i in 0..8 { l[i] = y[o + i * st - 1] }
            let dc = ((t.iter().chain(&l).map(|&v| v as u32).sum::<u32>() + 8) >> 4) as u8;
            q.fill(dc); best = best.min(satd(b, st, &q, 8, 8, 8));
            for r in 0..8 { q[r * 8..][..8].copy_from_slice(&t) } best = best.min(satd(b, st, &q, 8, 8, 8));
            for r in 0..8 { q[r * 8..][..8].fill(l[r]) } best = best.min(satd(b, st, &q, 8, 8, 8));
            intra.push(best + 4);
        } }
        Low { bw, bh, st, y, inter: vec![], mv: vec![], intra, tone: [tone(&s.y, s.w, s.h), tone(&s.u, s.w / 2, s.h / 2), tone(&s.v, s.w / 2, s.h / 2)] }
    }
    /// Find where each block was in the previous frame.
    pub fn track(&mut self, prev: &Low) {
        let (bw, bh, st) = (self.bw, self.bh, self.st); self.inter = self.intra.clone(); self.mv = vec![[0; 2]; bw * bh];
        if (prev.bw, prev.bh) != (bw, bh) { return }
        // In a fade, compare with a copy of the previous frame at the new brightness.
        let mut lit = vec![]; if let Some(f) = fade(prev, self) { let t = fade_table(f[0]); lit = prev.y.iter().map(|&v| t[v as usize]).collect(); if self.gap(&lit, |_| 0) * 10 > self.gap(&prev.y, |_| 0) * 9 { lit.clear() } }
        let py = if lit.is_empty() { &prev.y } else { &lit };
        let old = |i: usize| prev.mv.get(i).copied().unwrap_or([0; 2]);
        for by in 0..bh { for bx in 0..bw {
            let i = by * bw + bx; let o = (by * 8 + P) * st + bx * 8 + P; let b = &self.y[o..];
            let ok = |m: [i16; 2]| { let (x, y) = (bx as i32 * 8 + m[0] as i32, by as i32 * 8 + m[1] as i32); x >= -12 && y >= -12 && x <= bw as i32 * 8 + 3 && y <= bh as i32 * 8 + 3 };
            let at = |m: [i16; 2]| (o as isize + m[1] as isize * st as isize + m[0] as isize) as usize;
            // Vectors here are whole half-size pixels; the result is stored in full-size pixels.
            let full = |m: [i16; 2]| if ok(m) { sad(b, st, &py[at(m)..], st, 8, 8) + (m[0].unsigned_abs().min(8) + m[1].unsigned_abs().min(8)) as u32 / 2 } else { u32::MAX };
            let mut best = ([0i16; 2], full([0; 2]));
            if best.1 > 24 {
                let h = |m: [i16; 2]| [m[0] >> 1, m[1] >> 1];
                let c = [if bx > 0 { h(self.mv[i - 1]) } else { [0; 2] }, if by > 0 { h(self.mv[i - bw]) } else { [0; 2] }, if by > 0 && bx + 1 < bw { h(self.mv[i - bw + 1]) } else { [0; 2] }, h(old(i))];
                for m in c { if m != [0; 2] { let k = full(m); if k < best.1 { best = (m, k) } } }
                for _ in 0..16 { let c = best.0; for d in [[-2, 0], [-1, -2], [1, -2], [2, 0], [1, 2], [-1, 2]] { let m = [c[0] + d[0], c[1] + d[1]]; let k = full(m); if k < best.1 { best = (m, k) } } if best.0 == c { break } }
                let c = best.0; for d in [[-1, 0], [1, 0], [0, -1], [0, 1]] { let m = [c[0] + d[0], c[1] + d[1]]; let k = full(m); if k < best.1 { best = (m, k) } }
            }
            let c = best.0; let mut v = [c[0] * 2, c[1] * 2]; let mut k = satd(b, st, &py[at(c)..], st, 8, 8);
            if k > 24 { let mut q = [0u8; 64]; for d in [[-1, 0], [1, 0], [0, -1], [0, 1]] { let n = [c[0] + d[0], c[1] + d[1]]; if !ok(n) { continue }
                let (p, r) = (&py[at(c)..], &py[at(n)..]); for y in 0..8 { for x in 0..8 { q[y * 8 + x] = ((p[y * st + x] as u16 + r[y * st + x] as u16 + 1) >> 1) as u8 } }
                let s = satd(b, st, &q, 8, 8, 8); if s < k { k = s; v = [c[0] * 2 + d[0], c[1] * 2 + d[1]] } } }
            self.mv[i] = v; self.inter[i] = (k + 4).min(self.intra[i]);
        } }
    }
    /// Difference from another half-size plane, blocks displaced by `d(block)` samples.
    fn gap(&self, p: &[u8], d: impl Fn(usize) -> isize) -> u64 {
        (0..self.bw * self.bh).map(|i| { let o = (i / self.bw * 8 + P) * self.st + i % self.bw * 8 + P; sad(&self.y[o..], self.st, &p[(o as isize + d(i)) as usize..], self.st, 8, 8) as u64 }).sum()
    }
    /// How much of the picture the previous frame does not explain: 0 = still, 1 = all new.
    pub fn novelty(&self) -> f32 { let s = |v: &[u32]| v.iter().map(|&x| x as u64).sum::<u64>() as f32; if self.inter.is_empty() { 1. } else { s(&self.inter) / s(&self.intra).max(1.) } }
}

fn tone(p: &[u8], w: usize, h: usize) -> (f32, f32) {
    let (mut n, mut a, mut q) = (0u64, 0u64, 0u64); for y in (1..h).step_by(3) { for &v in p[y * w..(y + 1) * w].iter().step_by(3) { n += 1; a += v as u64; q += v as u64 * v as u64 } }
    let m = a as f32 / n.max(1) as f32; (m, (q as f32 / n.max(1) as f32 - m * m).max(0.).sqrt())
}
/// The brightness change that would turn the look of `a` into that of `b`, if there is one.
fn fade(a: &Low, b: &Low) -> Option<Fade> {
    let f: Fade = std::array::from_fn(|k| { let (a, b) = (a.tone[k], b.tone[k]); let w = if a.1 < 1. { 64 } else { (64. * b.1 / a.1).round().clamp(0., 127.) as i32 }; (w, (b.0 - a.0 * w as f32 / 64.).round().clamp(-128., 127.) as i32) });
    (f != [(64, 0); 3]).then_some(f)
}

/// `before`: the previous anchor. Quantizer changes and motion hints for frame `at` of the queue, the anchor after frame `from` (None: a key frame).
pub fn plan(before: Option<&Low>, q: &[&Low], at: usize, key: bool, strength: f32) -> Plan {
    let l = q[at]; let (bw, bh) = (l.bw, l.bh); let n = bw * bh; let mut prop = vec![0f32; n];
    for f in q[at + 1..].iter().rev() {
        let mut next = vec![0f32; n];
        for by in 0..bh { for bx in 0..bw { let i = by * bw + bx;
            let intra = f.intra[i] as f32; let give = (prop[i] + intra) * (1. - f.inter[i] as f32 / intra); if give <= 0. { continue }
            let (x, y) = (bx as i32 * 16 + f.mv[i][0] as i32, by as i32 * 16 + f.mv[i][1] as i32); let (cx, cy) = (x >> 4, y >> 4); let (fx, fy) = ((x & 15) as f32 / 16., (y & 15) as f32 / 16.);
            for (dx, dy, w) in [(0, 0, (1. - fx) * (1. - fy)), (1, 0, fx * (1. - fy)), (0, 1, (1. - fx) * fy), (1, 1, fx * fy)] {
                let (x, y) = (cx + dx, cy + dy); if w > 0. && x >= 0 && y >= 0 && x < bw as i32 && y < bh as i32 { next[y as usize * bw + x as usize] += give * w } }
        } }
        prop = next;
    }
    let dq = (0..n).map(|i| strength * (1. + prop[i] / l.intra[i] as f32).log2()).collect();
    // Follow each block back through the frames of the group to seed the motion search.
    let hint = if key { vec![] } else { (0..n).map(|i| { let (mut x, mut y) = ((i % bw * 16) as i32, (i / bw * 16) as i32); let o = (x, y);
        for f in q[..=at].iter().rev() { let (cx, cy) = (((x + 8) >> 4).clamp(0, bw as i32 - 1), ((y + 8) >> 4).clamp(0, bh as i32 - 1)); let m = f.mv[cy as usize * bw + cx as usize]; x += m[0] as i32; y += m[1] as i32 }
        [((x - o.0) * 4).clamp(-8000, 8000) as i16, ((y - o.1) * 4).clamp(-1900, 1900) as i16] }).collect() };
    let hint: Vec<[i16; 2]> = hint;
    let fade = before.filter(|b| !key && (b.bw, b.bh) == (bw, bh)).and_then(|b| { let f = fade(b, l)?; let t = fade_table(f[0]); let lit: Vec<u8> = b.y.iter().map(|&v| t[v as usize]).collect();
        let d = |i: usize| { let (x, y) = ((i % bw * 8) as isize, (i / bw * 8) as isize); let k = |v: i16, at: isize, n: usize| (v as isize / 8).clamp(-at - P as isize, (n * 8 + P - 8) as isize - at); k(hint[i][1], y, bh) * l.st as isize + k(hint[i][0], x, bw) };
        (l.gap(&lit, d) * 100 < l.gap(&b.y, d) * 97).then_some(f) });
    Plan { dq, hint, fade }
}
