//! H.264 High-profile encoder: I/P/B frames, fades, CABAC, 4x4 and 8x8 transforms, quarter-pel motion, adaptive quantization.
//! Each frame is cut into independent slices so threads never share mutable pixels.
use crate::cabac::{Bits, Cabac};
use crate::dsp::*;
use crate::tables::*;
use std::collections::VecDeque;
use std::sync::{mpsc, Arc, Condvar, Mutex};

const PAD: usize = 32;
const CPAD: usize = 16;
const EDGE: isize = 24;
/// Quantizer offsets from CRF for key frames, anchors and the frames between them. They put a given CRF at about
/// the quality x264 (medium) gives for the same number.
const QI: f32 = 3.; const QA: f32 = 3.; const QD: f32 = 5.;
/// Adaptive quantization: strength and the block energy (log2) that counts as average.
const AQ: f32 = 0.5; const AQ_MID: f32 = 13.5;
/// Early-exit threshold in units of lambda, normal and fast: below it more motion search is not worth its time.
const K_SEARCH: [f32; 2] = [4., 20.];
const ZS: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]; // coding order -> raster 4x4
const ZR: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]; // raster -> coding order
const QPC: [u8; 52] = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,29,30,31,32,32,33,34,34,35,35,36,36,37,37,37,38,38,38,39,39,39,39];

/// Planar 4:2:0 picture whose dimensions are padded to whole macroblocks.
#[derive(Clone)]
pub struct Yuv { pub w: usize, pub h: usize, pub y: Vec<u8>, pub u: Vec<u8>, pub v: Vec<u8> }
impl Yuv {
    pub fn new(w: usize, h: usize) -> Self {
        let (w, h) = (w.next_multiple_of(16), h.next_multiple_of(16));
        Yuv { w, h, y: vec![0; w * h], u: vec![128; w * h / 4], v: vec![128; w * h / 4] }
    }
}

/// A finished reference picture: padded planes, half-pel planes and the block vectors it was coded with.
#[derive(Default)]
struct Pic { y: Vec<u8>, hh: Vec<u8>, hv: Vec<u8>, hc: Vec<u8>, u: Vec<u8>, v: Vec<u8>, mbs: Vec<Mb> }

#[derive(Clone, Copy, PartialEq, Default)]
enum Kind { #[default] Skip, Dir, P16, P8, I4, I16 }
impl Kind { fn intra(self) -> bool { matches!(self, Kind::I4 | Kind::I16) } }

/// `mv`, `mvd`: per list and 8x8 block, zero where unused. `uses`: bit 0 = earlier picture, bit 1 = later one. `dir`: 8x8 blocks
/// of a B macroblock whose motion is derived, not sent. `Skip` and `Dir` derive all of it.
/// nz bits: 0..16 luma (raster), 16 luma DC, 17/18 chroma DC, 19..23 Cb AC, 23..27 Cr AC.
#[derive(Clone, Copy, Default)]
struct Mb { kind: Kind, t8: bool, cbp: u8, cmode: u8, qp: u8, nz: u32, mv: [Mv4; 2], mvd: [[[u8; 2]; 4]; 2], uses: [u8; 4], dir: u8, i4: [u8; 16] }
type Mv4 = [[i16; 2]; 4];

pub struct Config { pub width: usize, pub height: usize, pub fps: (u32, u32), pub crf: f32, pub keyint: u32, pub threads: usize, pub full_range: bool, /// Primaries, transfer and matrix as numbered by the standard (2: not said).
    pub color: [u8; 3], /// Shape of a pixel.
    pub sar: (u32, u32), /// Trade some size for speed.
    pub fast: bool, /// Keep every reconstructed picture (tests only; costs time).
    pub verify: bool }

/// The last of up to GROUP frames is coded first, from the previous anchor, and becomes the next anchor. The frames between are B-frames
/// that predict from both. Nothing depends on them, so they are coded alongside the next anchor.
pub const GROUP: usize = 4;
/// What the look-ahead knows about an anchor: how far to lower the quantizer of each macroblock, and where it probably moved from.
#[derive(Default)]
pub struct Plan { pub dq: Vec<f32>, pub hint: Vec<[i16; 2]>, pub fade: Option<Fade> }
/// Brightness change from the reference, per plane: (weight in 1/64, offset).
pub type Fade = [(i32, i32); 3];
pub fn fade_table((w, o): (i32, i32)) -> [u8; 256] { std::array::from_fn(|p| (((p as i32 * w + 32) >> 6) + o).clamp(0, 255) as u8) }
pub struct Encoder { cfg: Config, mbw: usize, mbh: usize, refp: Arc<Pic>, spare: Vec<Arc<Pic>>, pool: Arc<Pool>, threads: Vec<std::thread::JoinHandle<()>>, pending: VecDeque<Pending>, since_idr: u32, idr_id: u32, frame_num: u32, dist: usize, shown: u64, /// (display position, picture)
    pub recon: Vec<(u64, Vec<u8>)> }

/// Working memory of one slice, reused between frames.
#[derive(Default)]
struct Bufs { y: Vec<u8>, uv: [Vec<u8>; 2], mbs: Vec<Mb> }
/// One slice waiting for a thread.
struct Job { /// Brightness-adjusted copy of the reference luma, for the search.
    faded: Option<Arc<Vec<u8>>>, src: Arc<Yuv>, refp: [Arc<Pic>; 2], plan: Arc<Plan>, geo: Geo, done: mpsc::Sender<(usize, Vec<u8>, Bufs)>, idx: usize }
/// Two queues (reference frames first, because the next frames wait for them), the closed flag, spare buffers.
#[derive(Default)]
struct Pool { q: Mutex<(VecDeque<Job>, VecDeque<Job>, bool)>, cv: Condvar, spare: Mutex<Vec<Bufs>> }
struct Pending { done: mpsc::Receiver<(usize, Vec<u8>, Bufs)>, slices: usize, key: bool, show: u64, ready: Option<Vec<u8>> }

impl Pool {
    fn work(&self) {
        loop {
            let j = { let mut q = self.q.lock().unwrap(); loop {
                if let Some(j) = q.0.pop_front() { break j } if let Some(j) = q.1.pop_front() { break j }
                if q.2 { return } q = self.cv.wait(q).unwrap();
            } };
            let mut b = self.spare.lock().unwrap().pop().unwrap_or_default(); let g = &j.geo;
            b.y.resize(g.rows * 16 * g.ls, 0); for p in &mut b.uv { p.resize(g.rows * 8 * g.cs, 0) } b.mbs.resize(g.rows * g.mbw, Mb::default());
            let d = Slice::new(&j, &mut b).run(); let _ = j.done.send((j.idx, d, b));
        }
    }
}
impl Drop for Encoder { fn drop(&mut self) { { let mut q = self.pool.q.lock().unwrap(); q.0.clear(); q.1.clear(); q.2 = true } self.pool.cv.notify_all(); for t in self.threads.drain(..) { let _ = t.join(); } } }

/// `show`: position in display order.
pub struct Packet { pub data: Vec<u8>, pub key: bool, pub show: u64 }

fn nal(out: &mut Vec<u8>, hdr: u8, rbsp: &[u8]) {
    let at = out.len(); out.extend([0, 0, 0, 0, hdr]);
    out.reserve(rbsp.len() + rbsp.len() / 64);
    // Copy runs between 00 00 0x patterns; look at every second byte because a match needs two zeros.
    let (mut from, mut i) = (0, 1);
    while i < rbsp.len() {
        if rbsp[i] != 0 { i += 2; continue }
        let at = if rbsp[i - 1] == 0 && i > from { i - 1 } else { i }; // first zero of a possible pair
        if at + 2 < rbsp.len() && rbsp[at + 1] == 0 && rbsp[at + 2] <= 3 { out.extend(&rbsp[from..at + 2]); out.push(3); from = at + 2; i = from + 1 } else { i = at + 2 }
    }
    out.extend(&rbsp[from..]);
    let n = (out.len() - at - 4) as u32; out[at..at + 4].copy_from_slice(&n.to_be_bytes());
}

impl Encoder {
    pub fn new(cfg: Config) -> Self {
        let (mbw, mbh) = (cfg.width.div_ceil(16), cfg.height.div_ceil(16));
        let (l, c) = ((mbw * 16 + 2 * PAD) * (mbh * 16 + 2 * PAD), (mbw * 8 + 2 * CPAD) * (mbh * 8 + 2 * CPAD));
        let mk = || Pic { y: vec![0; l], hh: vec![0; l], hv: vec![0; l], hc: vec![0; l], u: vec![0; c], v: vec![0; c], mbs: vec![Mb::default(); mbw * mbh] };
        let pool = Arc::new(Pool::default()); let threads = (0..cfg.threads.max(1)).map(|_| { let p = pool.clone(); std::thread::spawn(move || p.work()) }).collect();
        Encoder { mbw, mbh, refp: Arc::new(mk()), spare: (0..3).map(|_| Arc::new(mk())).collect(), pool, threads, pending: VecDeque::new(), since_idr: 0, idr_id: 0, frame_num: 0, dist: 1, shown: 0, recon: vec![], cfg }
    }

    /// (SPS, PPS) as raw NAL units without length prefix.
    pub fn headers(&self) -> (Vec<u8>, Vec<u8>) {
        let c = &self.cfg; let mut b = Bits::default();
        let (fs, rate) = (self.mbw * self.mbh, (self.mbw * self.mbh) as f64 * c.fps.0 as f64 / c.fps.1 as f64);
        let lvl = [(31, 3600, 108000.), (40, 8192, 245760.), (42, 8704, 522240.), (51, 36864, 983040.), (52, 36864, 2073600.)]
            .iter().find(|l| fs <= l.1 && rate <= l.2 && self.mbw.max(self.mbh).pow(2) <= 8 * l.1).map_or(62, |l| l.0);
        b.u(8, 100); b.u(8, 0); b.u(8, lvl); b.ue(0); b.ue(1); b.ue(0); b.ue(0); b.u(1, 0); b.u(1, 0); b.ue(0); b.ue(0); b.ue(4); b.ue(2); b.u(1, 0);
        b.ue(self.mbw as u32 - 1); b.ue(self.mbh as u32 - 1); b.u(1, 1); b.u(1, 1);
        let (cx, cy) = ((self.mbw * 16 - c.width) as u32 / 2, (self.mbh * 16 - c.height) as u32 / 2);
        b.u(1, (cx + cy > 0) as u32); if cx + cy > 0 { b.ue(0); b.ue(cx); b.ue(0); b.ue(cy) }
        // VUI: square pixels, range + BT.601 matrix (what ffmpeg writes for JPEG input), constant frame rate.
        b.u(1, 1); b.u(1, 1); if c.sar.0 == c.sar.1 { b.u(8, 1) } else { b.u(8, 255); b.u(16, c.sar.0); b.u(16, c.sar.1) } b.u(1, 0);
        b.u(1, 1); b.u(3, 5); b.u(1, c.full_range as u32); b.u(1, 1); for v in c.color { b.u(8, v as u32) }
        b.u(1, 0); b.u(1, 1); b.u(16, c.fps.1 >> 16); b.u(16, c.fps.1 & 0xffff); b.u(16, (c.fps.0 * 2) >> 16); b.u(16, (c.fps.0 * 2) & 0xffff); b.u(1, 1);
        b.u(1, 0); b.u(1, 0); b.u(1, 0);
        b.u(1, 1); b.u(1, 1); b.ue(0); b.ue(0); b.ue(13); b.ue(11); b.ue(1); b.ue(2);
        b.u(1, 1); b.align(false);
        let mut p = Bits::default();
        p.ue(0); p.ue(0); p.u(1, 1); p.u(1, 0); p.ue(0); p.ue(0); p.ue(0); p.u(1, 1); p.u(2, 2); p.se(0); p.se(0); p.se(0); p.u(1, 1); p.u(1, 0); p.u(1, 0);
        p.u(1, 1); p.u(1, 0); p.se(0); p.u(1, 1); p.align(false);
        let wrap = |h: u8, r: &[u8]| { let mut o = vec![]; nal(&mut o, h, r); o.split_off(4) };
        (wrap(0x67, &b.out), wrap(0x68, &p.out))
    }

    /// How many frames the next `encode` call may take: 1 when a key frame is due.
    pub fn room(&self) -> usize { let left = (self.cfg.keyint - self.since_idr.min(self.cfg.keyint)) as usize; if self.since_idr == 0 || left == 0 { 1 } else { left.min(GROUP) } }
    /// Make the next frame a key frame (scene change).
    pub fn cut(&mut self) { self.since_idr = 0 }

    /// Encode up to `room()` consecutive frames; the last one becomes the reference for the next call.
    /// Returns finished packets in decoding order. Frames nothing depends on may still be in progress.
    pub fn encode(&mut self, srcs: &[Arc<Yuv>], plan: Plan) -> Vec<Packet> {
        assert!(!srcs.is_empty() && srcs.len() <= self.room());
        let key = self.since_idr == 0 || self.since_idr >= self.cfg.keyint;
        if key { self.since_idr = 0; self.idr_id ^= 1; self.frame_num = 0 }
        let (mbw, mbh, n) = (self.mbw, self.mbh, srcs.len()); let (ls, cs) = (mbw * 16 + 2 * PAD, mbw * 8 + 2 * CPAD);
        // The anchor is what the next frames wait for, so it is spread over all threads. Each slice costs a little compression.
        let nsa = self.cfg.threads.clamp(1, mbh.div_ceil(8)); let nsb = self.cfg.threads.div_ceil(2).clamp(1, mbh.div_ceil(8));
        let split = |k: usize| -> Vec<usize> { (0..=k).map(|i| i * mbh / k).collect() }; let (abounds, bbounds) = (split(nsa), split(nsb));
        let mut p = self.submit(&srcs[n - 1], [self.refp.clone(), self.refp.clone()], Arc::new(plan), n - 1, n, key, true, &abounds);
        let at = self.spare.iter_mut().position(|a| Arc::get_mut(a).is_some());
        let mut next = match at { Some(i) => self.spare.swap_remove(i), None => Arc::new(Pic { y: vec![0; self.refp.y.len()], hh: vec![0; self.refp.y.len()], hv: vec![0; self.refp.y.len()], hc: vec![0; self.refp.y.len()], u: vec![0; self.refp.u.len()], v: vec![0; self.refp.u.len()], mbs: vec![Mb::default(); mbw * mbh] }) };
        let pic = Arc::get_mut(&mut next).unwrap(); p.collect(&self.pool, &abounds, Some(&mut *pic), (mbw, ls, cs)); finish_ref(pic, mbw * 16, mbh * 16);
        if self.cfg.verify { let c = self.crop(&next); self.recon.push((p.show, c)) } self.pending.push_back(p);
        let prev = std::mem::replace(&mut self.refp, next); self.frame_num += 1; let none = Arc::new(Plan::default());
        for f in 0..n - 1 {
            let mut p = self.submit(&srcs[f], [prev.clone(), self.refp.clone()], none.clone(), f, n, false, false, &bbounds);
            if self.cfg.verify { let mut t = Pic { y: vec![0; self.refp.y.len()], u: vec![0; self.refp.u.len()], v: vec![0; self.refp.u.len()], mbs: self.refp.mbs.clone(), ..Default::default() }; p.collect(&self.pool, &bbounds, Some(&mut t), (mbw, ls, cs)); let c = self.crop(&t); self.recon.push((p.show, c)) }
            self.pending.push_back(p);
        }
        self.spare.push(prev); self.dist = n; self.since_idr += n as u32; self.shown += n as u64;
        self.take(2 * GROUP)
    }
    /// Queue the slices of frame `f` of a group of `n`.
    fn submit(&self, src: &Arc<Yuv>, refp: [Arc<Pic>; 2], plan: Arc<Plan>, f: usize, n: usize, key: bool, anchor: bool, bounds: &[usize]) -> Pending {
        let (mbw, mbh) = (self.mbw, self.mbh); let (tx, rx) = mpsc::channel(); let slices = bounds.len() - 1;
        let qp0 = (self.cfg.crf + if key { QI } else if anchor { QA } else { QD }).clamp(1., 51.);
        let faded = plan.fade.filter(|_| anchor && !key).map(|w| { let t = fade_table(w[0]); Arc::new(refp[0].y.iter().map(|&v| t[v as usize]).collect::<Vec<u8>>()) });
        { let mut q = self.pool.q.lock().unwrap(); for i in 0..slices {
            let tscale = if anchor { [(n * 256 / self.dist) as i32, 0] } else { [((f + 1) * 256 / n) as i32, (f + 1) as i32 * 256 / n as i32 - 256] };
            let td = (16384 + n as i32) / (2 * n as i32); let late = if anchor { 32 } else { ((2 * (f as i32 + 1) * td + 32) >> 6).clamp(-1024, 1023) >> 2 };
            let geo = Geo { late, fast: self.cfg.fast, intra: key, anchor, filter: anchor || self.cfg.verify, tscale, mbw, mbh, my0: bounds[i], rows: bounds[i + 1] - bounds[i], ls: mbw * 16 + 2 * PAD, cs: mbw * 8 + 2 * CPAD, poc: (self.since_idr + f as u32) * 2 & 255, frame_num: self.frame_num & 15, idr_id: self.idr_id, qp0 };
            let j = Job { faded: faded.clone(), src: src.clone(), refp: refp.clone(), plan: plan.clone(), geo, done: tx.clone(), idx: i }; if anchor { q.0.push_back(j) } else { q.1.push_back(j) }
        } }
        self.pool.cv.notify_all(); Pending { done: rx, slices, key, show: self.shown + f as u64, ready: None }
    }
    /// The packets still in progress.
    pub fn finish(&mut self) -> Vec<Packet> { self.take(0) }
    /// Hand out finished packets from the front, waiting only while more than `keep` frames are held.
    fn take(&mut self, keep: usize) -> Vec<Packet> {
        let mut out = vec![];
        while let Some(p) = self.pending.front_mut() {
            if p.ready.is_none() { if self.pending.len() <= keep { break } self.pending[0].collect(&self.pool, &[], None, (0, 0, 0)) }
            let p = self.pending.pop_front().unwrap(); out.push(Packet { data: p.ready.unwrap(), key: p.key, show: p.show });
        }
        out
    }

    fn crop(&self, r: &Pic) -> Vec<u8> {
        let (w, h) = (self.cfg.width, self.cfg.height); let (ls, cs) = (self.mbw * 16 + 2 * PAD, self.mbw * 8 + 2 * CPAD); let mut o = vec![];
        for y in 0..h { let a = (PAD + y) * ls + PAD; o.extend(&r.y[a..a + w]) }
        for p in [&r.u, &r.v] { for y in 0..h / 2 { let a = (CPAD + y) * cs + CPAD; o.extend(&p[a..a + w / 2]) } }
        o
    }
}
impl Pending {
    /// Wait for all slices, join their data and, if asked, copy their pixels into `pic`.
    fn collect(&mut self, pool: &Pool, bounds: &[usize], mut pic: Option<&mut Pic>, (mbw, ls, cs): (usize, usize, usize)) {
        let mut parts = vec![vec![]; self.slices];
        for _ in 0..self.slices {
            let (i, d, b) = self.done.recv().expect("encoder thread stopped"); parts[i] = d;
            if let Some(p) = pic.as_deref_mut() { let r = bounds[i];
                p.y[(PAD + r * 16) * ls..][..b.y.len()].copy_from_slice(&b.y); for (d, s) in [&mut p.u, &mut p.v].into_iter().zip(&b.uv) { d[(CPAD + r * 8) * cs..][..s.len()].copy_from_slice(s) } p.mbs[r * mbw..][..b.mbs.len()].copy_from_slice(&b.mbs) }
            pool.spare.lock().unwrap().push(b);
        }
        self.ready = Some(parts.concat());
    }
}

/// Extend borders and build the three half-pel planes.
fn finish_ref(p: &mut Pic, w: usize, h: usize) {
    extend(&mut p.y, w, h, PAD); extend(&mut p.u, w / 2, h / 2, CPAD); extend(&mut p.v, w / 2, h / 2, CPAD);
    hpel(&p.y, w + 2 * PAD, w, 0, h + 2 * PAD, &mut p.hh, &mut p.hv, &mut p.hc);
}

fn extend(p: &mut [u8], w: usize, h: usize, pad: usize) {
    let st = w + 2 * pad;
    for y in pad..pad + h {
        let r = &mut p[y * st..(y + 1) * st]; let (a, b) = (r[pad], r[pad + w - 1]);
        r[..pad].fill(a); r[pad + w..].fill(b);
    }
    for y in 0..pad { p.copy_within(pad * st..(pad + 1) * st, y * st); p.copy_within((pad + h - 1) * st..(pad + h) * st, (pad + h + y) * st) }
}

fn hpel(y: &[u8], st: usize, w: usize, row0: usize, rows: usize, hh: &mut [u8], hv: &mut [u8], hc: &mut [u8]) {
    let (x0, n) = (PAD - EDGE as usize, w + 2 * EDGE as usize);
    let mut t = vec![0i16; n + 5];
    for (i, ((h, v), c)) in hh.chunks_mut(st).zip(hv.chunks_mut(st)).zip(hc.chunks_mut(st)).enumerate() {
        let r = row0 + i; if r < 3 || r + 3 >= rows { continue }
        let line = |k: usize, x: usize, n: usize| { let a = (r + k - 2) * st + x; &y[a..a + n] };
        #[inline(always)] fn tap(a: u8, b: u8, c: u8, d: u8, e: u8, f: u8) -> i16 { a as i16 + f as i16 - 5 * (b as i16 + e as i16) + 20 * (c as i16 + d as i16) }
        #[inline(always)] fn rnd(v: i16) -> u8 { ((v + 16) >> 5).clamp(0, 255) as u8 }
        let q: [&[u8]; 6] = std::array::from_fn(|k| line(2, x0 + k - 2, n));
        let h = &mut h[x0..x0 + n]; for x in 0..n { h[x] = rnd(tap(q[0][x], q[1][x], q[2][x], q[3][x], q[4][x], q[5][x])) }
        let m = n + 5; let q: [&[u8]; 6] = std::array::from_fn(|k| line(k, x0 - 2, m));
        for x in 0..m { t[x] = tap(q[0][x], q[1][x], q[2][x], q[3][x], q[4][x], q[5][x]) }
        let v = &mut v[x0..x0 + n]; for x in 0..n { v[x] = rnd(t[x + 2]) }
        let c = &mut c[x0..x0 + n]; let q: [&[i16]; 6] = std::array::from_fn(|k| &t[k..k + n]);
        for x in 0..n {
            let s = q[0][x] as i32 + q[5][x] as i32 - 5 * (q[1][x] as i32 + q[4][x] as i32) + 20 * (q[2][x] as i32 + q[3][x] as i32);
            c[x] = ((s + 512) >> 10).clamp(0, 255) as u8;
        }
    }
}

/// Position and frame-level settings of a slice.
#[derive(Clone, Copy)]
struct Geo { fast: bool, intra: bool, anchor: bool, filter: bool, tscale: [i32; 2], /// Weight of the later picture in averages, in 1/64.
    late: i32, poc: u32, frame_num: u32, idr_id: u32, mbw: usize, mbh: usize, my0: usize, rows: usize, ls: usize, cs: usize, qp0: f32 }
struct Slice<'a> { g: Geo, src: &'a Yuv, refp: [&'a Pic; 2], fade: Option<Box<[[u8; 256]; 3]>>, faded: Option<&'a [u8]>, plan: &'a Plan, y: &'a mut [u8], uv: [&'a mut [u8]; 2], mbs: &'a mut [Mb], old: &'a [Mb], last_qp: i32, last_dqp: bool, cabac: Cabac }
impl std::ops::Deref for Slice<'_> { type Target = Geo; #[inline(always)] fn deref(&self) -> &Geo { &self.g } }

/// Coded levels of one macroblock.
#[derive(Clone, Copy)]
struct Lev { y: Soa, ydc: [i16; 16], c: Soa, cdc: [[i16; 4]; 2] }

fn mv_bits(d: i32) -> u32 { if d == 0 { 1 } else { 2 * (32 - d.unsigned_abs().leading_zeros()) + 1 } }

impl<'a> Slice<'a> {
    fn new(j: &'a Job, b: &'a mut Bufs) -> Self {
        let g = j.geo; let q = g.qp0.round() as i32; let [u, v] = &mut b.uv;
        Slice { g, src: &j.src, refp: [&j.refp[0], &j.refp[1]], fade: j.faded.as_ref().and(j.plan.fade).map(|w| Box::new(w.map(fade_table))), faded: j.faded.as_ref().map(|v| &v[..]), plan: &j.plan, y: &mut b.y, uv: [u, v], mbs: &mut b.mbs, old: &j.refp[1].mbs[g.my0 * g.mbw..], last_qp: q, last_dqp: false, cabac: Cabac::new(q, g.intra) }
    }
    fn run(mut self) -> Vec<u8> {
        let total = self.rows * self.mbw;
        for i in 0..total {
            if self.intra || self.anchor { self.macroblock(i % self.mbw, i / self.mbw) } else { self.macroblock_b(i % self.mbw, i / self.mbw) }
            if i + 1 < total { self.cabac.term0() }
        }
        if self.filter { self.deblock() }
        let mut b = Bits::default();
        b.ue((self.my0 * self.mbw) as u32); b.ue(if self.intra { 7 } else if self.anchor { 5 } else { 6 }); b.ue(0); b.u(4, self.frame_num);
        if self.intra { b.ue(self.idr_id) } b.u(8, self.poc);
        if self.intra { b.u(2, 0) } else if self.anchor {
            b.u(1, 0); b.u(1, 0); b.ue(6); b.ue(6);
            match self.fade.as_ref().and(self.plan.fade) { None => b.u(2, 0), Some(w) => { b.u(1, 1); b.se(w[0].0); b.se(w[0].1); b.u(1, 1); for k in 1..3 { b.se(w[k].0); b.se(w[k].1) } } }
            b.u(1, 0); b.ue(0)
        } else { b.u(1, 1); b.u(1, 0); b.u(1, 0); b.u(1, 0); b.ue(0) }
        b.se(self.qp0.round() as i32 - 26); b.ue(2); b.se(0); b.se(0); b.align(true);
        let mut out = b.out; out.extend(self.cabac.finish());
        let mut n = vec![]; nal(&mut n, if self.g.intra { 0x65 } else if self.g.anchor { 0x41 } else { 0x01 }, &out); n
    }

    /// Variance-based quantizer: flat areas get more bits, busy areas fewer.
    fn pick_qp(&self, mx: usize, my: usize) -> i32 {
        let w = self.src.w; let my = self.my0 + my; let c = (my * 8) * w / 2 + mx * 8;
        let e = variance(&self.src.y[my * 16 * w + mx * 16..], w, 16) + variance(&self.src.u[c..], w / 2, 8) + variance(&self.src.v[c..], w / 2, 8);
        let aq = (AQ * ((e.max(1) as f32).log2() - AQ_MID)).clamp(-10., 6.);
        (self.qp0 + aq - self.plan.dq.get(my * self.mbw + mx).map_or(0., |v| v.min(14.))).round().clamp(1., 51.) as i32
    }

    // ---- motion vector prediction -------------------------------------------------
    /// Motion state of an 8x8 block in list `l`: None = unavailable, Some((uses the list, mv)).
    fn nb(&self, l: usize, mx: isize, my: isize, b: usize) -> Option<(bool, [i16; 2])> {
        if mx < 0 || my < 0 || mx >= self.mbw as isize { return None }
        let m = &self.mbs[my as usize * self.mbw + mx as usize]; Some((m.uses[b] >> l & 1 != 0, m.mv[l][b]))
    }
    /// The neighbours A, B, C (or D) that predict a block. `b`: 0..4 = 8x8 block, 4 = whole macroblock. `m` holds what is already chosen here.
    #[inline(always)]
    fn around(&self, l: usize, mx: usize, my: usize, b: usize, m: &Mb) -> [Option<(bool, [i16; 2])>; 3] {
        let (x, y) = (mx as isize, my as isize); let c = |i: usize| Some((m.uses[i] >> l & 1 != 0, m.mv[l][i])); let nb = |x, y, b| self.nb(l, x, y, b);
        let (a, bb, cc, d) = match b {
            0 => (nb(x - 1, y, 1), nb(x, y - 1, 2), nb(x, y - 1, 3), nb(x - 1, y - 1, 3)),
            1 => (c(0), nb(x, y - 1, 3), nb(x + 1, y - 1, 2), nb(x, y - 1, 2)),
            2 => (nb(x - 1, y, 3), c(0), c(1), nb(x - 1, y, 1)),
            3 => (c(2), c(1), None, c(0)),
            _ => (nb(x - 1, y, 1), nb(x, y - 1, 2), nb(x + 1, y - 1, 2), nb(x - 1, y - 1, 3)),
        };
        [a, bb, cc.or(d)]
    }
    fn mvp(&self, l: usize, mx: usize, my: usize, b: usize, m: &Mb) -> [i16; 2] {
        let [a, bb, cc] = self.around(l, mx, my, b, m);
        if bb.is_none() && cc.is_none() { if let Some((_, m)) = a { return m } }
        let v = [a, bb, cc].map(|n| n.unwrap_or((false, [0; 2])));
        if v.iter().filter(|n| n.0).count() == 1 { return v.iter().find(|n| n.0).unwrap().1 }
        let med = |i: usize| { let (a, b, c) = (v[0].1[i], v[1].1[i], v[2].1[i]); a.max(b).min(a.min(b).max(c)) };
        [med(0), med(1)]
    }
    fn skip_mv(&self, mx: usize, my: usize, mvp: [i16; 2]) -> [i16; 2] {
        match (self.nb(0, mx as isize - 1, my as isize, 1), self.nb(0, mx as isize, my as isize - 1, 2)) {
            (None, _) | (_, None) | (Some((true, [0, 0])), _) | (_, Some((true, [0, 0]))) => [0; 2], _ => mvp,
        }
    }
    /// Derived motion of a B macroblock (spatial direct): the neighbours' lists and median vectors, zero where the later anchor stood still.
    fn direct(&self, mx: usize, my: usize, m: &mut Mb) {
        let mut uses = 0; let e = Mb::default(); let mut mv = [[0i16; 2]; 2];
        for l in 0..2 { if self.around(l, mx, my, 4, &e).iter().any(|n| n.is_some_and(|n| n.0)) { uses |= 1 << l; mv[l] = self.mvp(l, mx, my, 4, &e) } }
        if uses == 0 { uses = 3 } m.uses = [uses; 4]; let c = &self.old[my * self.mbw + mx];
        for b in 0..4 { let still = !c.kind.intra() && c.mv[0][b].iter().all(|v| v.abs() <= 1); for l in 0..2 { m.mv[l][b] = if still { [0; 2] } else { mv[l] } } }
    }
    /// Is the block (macroblock position, full macroblock size) inside the padded reference?
    fn mv_ok(&self, mx: usize, my: usize, mv: [i16; 2]) -> bool {
        let (x, y) = ((mx * 16) as isize + (mv[0] >> 2) as isize, ((self.my0 + my) * 16) as isize + (mv[1] >> 2) as isize);
        x >= -20 && y >= -20 && x <= (self.mbw * 16) as isize + 3 && y <= (self.mbh * 16) as isize + 3 && mv[1].abs() < 2000 && mv[0].abs() < 8000
    }

    // ---- motion compensation ------------------------------------------------------
    /// Luma prediction for the block at luma (px, py). Whole- and half-pel positions borrow the plane directly.
    #[inline(always)]
    fn luma<'b>(&'b self, l: usize, px: usize, py: usize, mv: [i16; 2], w: usize, h: usize, buf: &'b mut [u8; 256]) -> (&'b [u8], usize) {
        const R0: [u8; 16] = [0, 1, 1, 1, 0, 1, 1, 1, 2, 3, 3, 3, 0, 1, 1, 1];
        const R1: [u8; 16] = [0, 0, 1, 0, 2, 2, 3, 2, 2, 2, 3, 2, 2, 2, 3, 2];
        let r = self.refp[l]; let pl = |i: u8| match i { 0 => &r.y, 1 => &r.hh, 2 => &r.hv, _ => &r.hc };
        let (fx, fy) = (mv[0] & 3, mv[1] & 3); let q = (fy * 4 + fx) as usize;
        let o = ((py + PAD) as isize + (mv[1] >> 2) as isize) as usize * self.ls + ((px + PAD) as isize + (mv[0] >> 2) as isize) as usize;
        let a = &pl(R0[q])[o + (fy == 3) as usize * self.ls..];
        if q & 5 == 0 { let Some(t) = &self.fade else { return (a, self.ls) }; for y in 0..h { for x in 0..w { buf[y * 16 + x] = t[0][a[y * self.ls + x] as usize] } } return (buf, 16) }
        let b = &pl(R1[q])[o + (fx == 3) as usize..];
        for y in 0..h {
            let (a, b, d) = (&a[y * self.ls..][..w], &b[y * self.ls..][..w], &mut buf[y * 16..][..w]);
            for x in 0..w { d[x] = ((a[x] as u16 + b[x] as u16 + 1) >> 1) as u8 }
            if let Some(t) = &self.fade { for d in d { *d = t[0][*d as usize] } }
        }
        (buf, 16)
    }
    fn chroma(&self, l: usize, px: usize, py: usize, mv: [i16; 2], n: usize, out: &mut [[u8; 64]; 2], at: usize) {
        if n == 8 { self.chroma_n::<8>(l, px, py, mv, out, at) } else { self.chroma_n::<4>(l, px, py, mv, out, at) }
    }
    /// Prediction of a whole macroblock from its vectors, averaged where it uses both lists.
    fn predict(&self, mx: usize, my: usize, m: &Mb, pred: &mut [u8; 256], puv: &mut [[u8; 64]; 2]) {
        if m.uses == [m.uses[0]; 4] && m.mv.iter().all(|v| *v == [v[0]; 4]) { self.predict_part(mx, my, m, 0, 16, pred, puv) } else { for b in 0..4 { self.predict_part(mx, my, m, b, 8, pred, puv) } }
    }
    fn predict_part(&self, mx: usize, my: usize, m: &Mb, b: usize, n: usize, pred: &mut [u8; 256], puv: &mut [[u8; 64]; 2]) {
        let (x, y) = (b & 1, b >> 1); let (px, py) = (mx * 16 + x * 8, (self.my0 + my) * 16 + y * 8); let (o, oc) = (y * 128 + x * 8, y * 32 + x * 4); let u = m.uses[b]; let l = (u & 1 == 0) as usize;
        let mut t = [0; 256]; let (p, st) = self.luma(l, px, py, m.mv[l][b], n, n, &mut t); copy(&mut pred[o..], 16, p, st, n, n); self.chroma(l, px / 2, py / 2, m.mv[l][b], n / 2, puv, oc);
        if u == 3 {
            let mut t = [0; 256]; let (p, st) = self.luma(1, px, py, m.mv[1][b], n, n, &mut t); blend(self.late, &mut pred[o..], 16, p, st, n, n);
            let mut t = [[0; 64]; 2]; self.chroma(1, px / 2, py / 2, m.mv[1][b], n / 2, &mut t, oc); for k in 0..2 { blend(self.late, &mut puv[k][oc..], 8, &t[k][oc..], 8, n / 2, n / 2) }
        }
    }
    fn chroma_n<const N: usize>(&self, l: usize, px: usize, py: usize, mv: [i16; 2], out: &mut [[u8; 64]; 2], at: usize) {
        let (fx, fy) = ((mv[0] & 7) as u16, (mv[1] & 7) as u16);
        let o = ((py + CPAD) as isize + (mv[1] >> 3) as isize) as usize * self.cs + ((px + CPAD) as isize + (mv[0] >> 3) as isize) as usize;
        let (a, b, c, d) = ((8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy);
        for (k, (p, out)) in [&self.refp[l].u, &self.refp[l].v].into_iter().zip(out).enumerate() { for y in 0..N {
            let (r, s) = (&p[o + y * self.cs..][..N + 1], &p[o + (y + 1) * self.cs..][..N + 1]); let t = &mut out[at + y * 8..][..N];
            if fx | fy == 0 { t.copy_from_slice(&r[..N]) } else { for x in 0..N { t[x] = ((a * r[x] as u16 + b * r[x + 1] as u16 + c * s[x] as u16 + d * s[x + 1] as u16 + 32) >> 6) as u8 } }
            if let Some(w) = &self.fade { for t in t { *t = w[k + 1][*t as usize] } }
        } }
    }

    /// Motion search around the best candidate. Returns (mv, SATD + rate cost).
    fn search(&self, l: usize, mx: usize, my: usize, bx: usize, by: usize, w: usize, mvp: [i16; 2], cands: &[[i16; 2]], lam: u32) -> ([i16; 2], u32) {
        let (px, py) = (mx * 16 + bx, (self.my0 + my) * 16 + by); let sw = self.src.w; let src = &self.src.y[py * sw + px..];
        let plane = self.faded.unwrap_or(&self.refp[l].y);
        let rate = |m: [i16; 2]| (lam * (mv_bits((m[0] - mvp[0]) as i32) + mv_bits((m[1] - mvp[1]) as i32))) >> 4;
        let full = |m: [i16; 2]| { if !self.mv_ok(mx, my, m) { return u32::MAX }
            let o = ((py + PAD) as isize + (m[1] >> 2) as isize) as usize * self.ls + ((px + PAD) as isize + (m[0] >> 2) as isize) as usize;
            sad(src, sw, &plane[o..], self.ls, w, w) + rate(m) };
        let mut best = ([0i16; 2], full([0; 2]));
        let mut seen = [[0i16; 2]; 8]; let mut ns = 1;
        for c in cands { let m = [(c[0] + 2) & !3, (c[1] + 2) & !3];
            if seen[..ns].contains(&m) { continue } if ns < 8 { seen[ns] = m; ns += 1 }
            let k = full(m); if k < best.1 { best = (m, k) } }
        let area = (w * w) as f32 / 256.; let lim = |k: f32| (k * area * lam as f32) as u32;
        let rough = best.1 > lim(K_SEARCH[self.fast as usize]);
        if rough { for _ in 0..12 {
            let c = best.0;
            for d in [[-8, 0], [-4, -8], [4, -8], [8, 0], [4, 8], [-4, 8]] { let m = [c[0] + d[0], c[1] + d[1]]; let k = full(m); if k < best.1 { best = (m, k) } }
            if best.0 == c { break }
        } }
        let c = best.0;
        if rough { for d in [[-4, 0], [4, 0], [0, -4], [0, 4], [-4, -4], [4, -4], [-4, 4], [4, 4]] { let m = [c[0] + d[0], c[1] + d[1]]; let k = full(m); if k < best.1 { best = (m, k) } } }
        let mut buf = [0; 256];
        let mut sub = |m: [i16; 2]| { if !self.mv_ok(mx, my, m) { return u32::MAX }
            let (p, st) = self.luma(l, px, py, m, w, w, &mut buf); satd(src, sw, p, st, w, w) + rate(m) };
        best.1 = sub(best.0);
        if self.mv_ok(mx, my, mvp) && mvp != best.0 { let k = sub(mvp); if k < best.1 { best = (mvp, k) } }
        if best.1 <= lim(K_SEARCH[self.fast as usize]) { return best }
        for (step, iters) in [(2, 1), (1, 2)] { for _ in 0..iters {
            let c = best.0;
            for d in [[-step, 0], [step, 0], [0, -step], [0, step]] { let m = [c[0] + d[0], c[1] + d[1]]; let k = sub(m); if k < best.1 { best = (m, k) } }
            if best.0 == c { break }
        } }
        best
    }

    // ---- intra prediction ---------------------------------------------------------
    fn intra_block(p: &[u8], o: usize, st: usize, n: usize, mode: u8, left: bool, top: bool, chroma: bool, out: &mut [u8]) -> bool {
        // mode: 0 vertical, 1 horizontal, 2 DC, 3 plane
        match mode {
            0 => { if !top { return false } for y in 0..n { out[y * n..][..n].copy_from_slice(&p[o - st..][..n]) } }
            1 => { if !left { return false } for y in 0..n { out[y * n..][..n].fill(p[o + y * st - 1]) } }
            2 if !chroma => {
                let t: u32 = if top { p[o - st..][..16].iter().map(|&v| v as u32).sum() } else { 0 };
                let l: u32 = if left { (0..16).map(|y| p[o + y * st - 1] as u32).sum() } else { 0 };
                out[..256].fill(match (left, top) { (true, true) => (t + l + 16) >> 5, (false, false) => 128, _ => (t + l + 8) >> 4 } as u8);
            }
            2 => for (bx, by) in [(0, 0), (4, 0), (0, 4), (4, 4)] {
                let t = || p[o - st + bx..][..4].iter().map(|&v| v as u32).sum::<u32>();
                let l = || (0..4).map(|y| p[o + (by + y) * st - 1] as u32).sum::<u32>();
                let v = match (left, top) {
                    (false, false) => 128,
                    (true, true) if bx == by => (t() + l() + 4) >> 3,
                    (true, true) if bx > 0 => (t() + 2) >> 2, (true, true) => (l() + 2) >> 2,
                    (true, false) => (l() + 2) >> 2, (false, true) => (t() + 2) >> 2,
                };
                for y in by..by + 4 { out[y * 8 + bx..][..4].fill(v as u8) }
            },
            _ => {
                if !(left && top) { return false }
                let h = n / 2; let t = |i: usize| p[o - st - 1 + i] as i32; let l = |i: usize| p[o - st - 1 + i * st] as i32;
                let (mut a, mut b) = (0, 0); for i in 1..=h { a += i as i32 * (t(h + i) - t(h - i)); b += i as i32 * (l(h + i) - l(h - i)) }
                let (b, c) = if n == 16 { ((5 * a + 32) >> 6, (5 * b + 32) >> 6) } else { ((34 * a + 32) >> 6, (34 * b + 32) >> 6) };
                let k = 16 * (t(n) + l(n)); let m = h as i32 - 1;
                for y in 0..n { for x in 0..n { out[y * n + x] = ((k + b * (x as i32 - m) + c * (y as i32 - m) + 16) >> 5).clamp(0, 255) as u8 } }
            }
        }
        true
    }

    /// Predict, choose and reconstruct all sixteen 4x4 blocks. Returns the cost.
    fn intra4(&mut self, mx: usize, my: usize, qp: i32, lam: u32, lim: u32, modes: &mut [u8; 16], lev: &mut Soa, nz: &mut u32) -> u32 {
        let sw = self.src.w; let mut cost = (lam * 8) >> 4; *nz = 0;
        for r in ZS {
            let (bx, by) = (r & 3, r >> 2); let o = (my * 16 + by * 4) * self.ls + PAD + mx * 16 + bx * 4;
            let so = ((self.my0 + my) * 16 + by * 4) * sw + mx * 16 + bx * 4; let s = &self.src.y[so..];
            let (left, top) = (bx > 0 || mx > 0, by > 0 || my > 0);
            let tr = if by == 0 { my > 0 && (bx < 3 || mx + 1 < self.mbw) } else { bx < 3 && ZR[r - 3] < ZR[r] };
            // e[0..4] = left bottom..top, e[4] = corner, e[5..13] = top, top-right
            let p = &*self.y; let mut e = [128i32; 13]; let st = self.ls;
            if left { for i in 0..4 { e[3 - i] = p[o + i * st - 1] as i32 } }
            if left && top { e[4] = p[o - st - 1] as i32 }
            if top { for i in 0..8 { e[5 + i] = p[o - st + if tr { i } else { i.min(3) }] as i32 } }
            let pm = self.pred_mode(mx, my, r, modes);
            let mut best = (u32::MAX, 0u8, [0u8; 16]);
            for m in 0..9u8 {
                let ok = match m { 0 | 3 | 7 => top, 1 | 8 => left, 2 => true, _ => left && top }; if !ok { continue }
                let q = pred4(&e, m, left, top);
                let c = satd4(s, sw, &q, 4) + ((lam * if m == pm { 1 } else { 4 }) >> 4);
                if c < best.0 { best = (c, m, q) }
            }
            cost += best.0; if cost > lim { return u32::MAX }
            modes[r] = best.1; let mut l = [0; 16];
            if code4(s, sw, &best.2, &mut self.y[o..], st, qp, 85, &mut l) { *nz |= 1 << r }
            for i in 0..16 { lev[i][r] = l[i] }
        }
        cost
    }
    /// The same with 8x8 blocks and the 8x8 transform.
    fn intra8(&mut self, mx: usize, my: usize, qp: i32, lam: u32, lim: u32, modes: &mut [u8; 16], lev: &mut Soa, nz: &mut u32) -> u32 {
        let sw = self.src.w; let mut cost = (lam * 8) >> 4; *nz = 0; let st = self.ls;
        for b in 0..4 {
            let (bx, by) = (b & 1, b >> 1); let r = by * 8 + bx * 2; let o = (my * 16 + by * 8) * st + PAD + mx * 16 + bx * 8;
            let s = &self.src.y[((self.my0 + my) * 16 + by * 8) * sw + mx * 16 + bx * 8..];
            let (left, top) = (bx > 0 || mx > 0, by > 0 || my > 0); let tr = match b { 0 => my > 0, 1 => my > 0 && mx + 1 < self.mbw, 2 => true, _ => false };
            // Border as in `intra4`: left bottom to top, corner, top, top-right; then smoothed.
            let p = &*self.y; let mut e = [128i32; 25];
            if left { for i in 0..8 { e[7 - i] = p[o + i * st - 1] as i32 } }
            if top { for i in 0..16 { e[9 + i] = p[o - st + if tr { i } else { i.min(7) }] as i32 } }
            let corner = left && top; if corner { e[8] = p[o - st - 1] as i32 }
            let mut f = e; let g = |a: i32, b: i32, c: i32| (a + 2 * b + c + 2) >> 2;
            if top { for i in 10..24 { f[i] = g(e[i - 1], e[i], e[i + 1]) } f[24] = g(e[23], e[24], e[24]); f[9] = g(if corner { e[8] } else { e[9] }, e[9], e[10]) }
            if left { for i in 1..7 { f[i] = g(e[i - 1], e[i], e[i + 1]) } f[0] = g(e[0], e[0], e[1]); f[7] = g(if corner { e[8] } else { e[7] }, e[7], e[6]) }
            if corner { f[8] = g(e[7], e[8], e[9]) }
            let pm = self.pred_mode(mx, my, r, modes); let mut best = (u32::MAX, 0u8, [0u8; 64]);
            let sum = |a: &[i32]| a.iter().sum::<i32>(); let dc = match (left, top) { (true, true) => (sum(&f[..8]) + sum(&f[9..17]) + 8) >> 4, (true, false) => (sum(&f[..8]) + 4) >> 3, (false, true) => (sum(&f[9..17]) + 4) >> 3, _ => 128 };
            let x3 = sa8d_x3(s, sw, f[9..17].try_into().unwrap(), &std::array::from_fn(|i| f[7 - i]), dc);
            for m in [2, 0, 1, 3, 4, 5, 6, 7, 8u8] {
                let ok = match m { 0 | 3 | 7 => top, 1 | 8 => left, 2 => true, _ => corner }; if !ok { continue }
                if m == 3 && (best.0 as f32) < 100. * lam as f32 { break }
                let bits = (lam * if m == pm { 1 } else { 4 }) >> 4;
                if m < 3 { let c = x3[m as usize] + bits; if c < best.0 { best.0 = c; best.1 = m } }
                else { let q = pred8(&f, m, left, top); let c = sa8d1(s, sw, &q) + bits; if c < best.0 { best = (c, m, q) } }
            }
            if best.1 < 3 { best.2 = pred8(&f, best.1, left, top) }
            cost += best.0; if cost > lim { return u32::MAX }
            for k in [0, 1, 4, 5] { modes[r + k] = best.1 }
            if code8(s, sw, &best.2, &mut self.y[o..], st, qp, 85, lev, bx * 8, by * 8) { *nz |= 0x33 << r }
        }
        cost
    }
    fn pred_mode(&self, mx: usize, my: usize, r: usize, cur: &[u8; 16]) -> u8 {
        let (bx, by) = (r & 3, r >> 2); let get = |m: &Mb, b: usize| if m.kind == Kind::I4 { m.i4[b] } else { 2 };
        let i = my * self.mbw + mx;
        let a = if bx > 0 { cur[r - 1] } else if mx > 0 { get(&self.mbs[i - 1], r + 3) } else { return 2 };
        let b = if by > 0 { cur[r - 4] } else if my > 0 { get(&self.mbs[i - self.mbw], r + 12) } else { return 2 };
        a.min(b)
    }

    // ---- macroblock ---------------------------------------------------------------
    fn macroblock(&mut self, mx: usize, my: usize) {
        let i = my * self.mbw + mx; let sw = self.src.w; let py = self.my0 + my; let (ls, cs) = (self.ls, self.cs);
        let (so, sc) = (py * 16 * sw + mx * 16, py * 8 * (sw / 2) + mx * 8);
        let (o, oc) = (my * 16 * ls + PAD + mx * 16, my * 8 * cs + CPAD + mx * 8);
        let src = self.src; let sy = &src.y[so..]; let suv = [&src.u[sc..], &src.v[sc..]];
        let qp = self.pick_qp(mx, my); let lam = lambda(qp); let lam2 = lambda2(qp);
        let mut m = Mb { qp: qp as u8, ..Default::default() };
        let mut lev = Lev { y: [[0; 16]; 16], ydc: [0; 16], c: [[0; 16]; 16], cdc: [[0; 4]; 2] };
        let (mut pred, mut puv) = ([0u8; 256], [[0u8; 64]; 2]);
        // Best inter choice so far, already reconstructed in place: squared error + lambda * bits.
        let mut inter = f32::MAX; let mut satd_inter = u32::MAX; let mut c16 = (u32::MAX, 2);
        if self.intra { c16 = self.intra16(mx, my, o, sy, 4) }
        if !self.intra {
            m.uses = [1; 4]; let mvp = self.mvp(0, mx, my, 4, &m); let smv = self.skip_mv(mx, my, mvp); let mut coded = None; let mut skip = f32::MAX;
            if self.mv_ok(mx, my, smv) {
                let mut t = [0; 256]; let (p, st) = self.luma(0, mx * 16, py * 16, smv, 16, 16, &mut t);
                let d = sad(sy, sw, p, st, 16, 16);
                if d < 100 + (40. * 2f32.powf(qp as f32 / 6.)) as u32 {
                    copy(&mut pred, 16, p, st, 16, 16);
                    self.chroma(0, mx * 8, py * 8, smv, 8, &mut puv, 0);
                    skip = (ssd(sy, sw, &pred, 16, 16, 16) + ssd(suv[0], sw / 2, &puv[0], 8, 8, 8) + ssd(suv[1], sw / 2, &puv[1], 8, 8, 8)) as f32 + lam2;
                    if skip < 150. * lam2 { self.code_inter(sy, suv, &pred, &puv, qp, &mut m, &mut lev); coded = Some(smv); }
                    if coded.is_some() && m.cbp == 0 && skip < 150. * lam2 {
                        copy(&mut self.y[o..], ls, &pred, 16, 16, 16); for k in 0..2 { copy(&mut self.uv[k][oc..], cs, &puv[k], 8, 8, 8) }
                        m.mv[0] = [smv; 4]; return self.put_skip(mx, my, m);
                    }
                }
            }
            c16 = self.intra16(mx, my, o, sy, 3);
            let (spred, spuv) = (pred, puv);
            let sc = |v: [i16; 2]| v.map(|x| ((x as i32 * self.tscale[0]) >> 8) as i16);
            let mut cands = [mvp, sc(self.old[i].mv[0][0]), sc(self.old[i].mv[0][3]), smv, mvp, self.plan.hint.get(i + self.my0 * self.mbw).copied().unwrap_or(mvp)];
            if mx > 0 { cands[4] = self.mbs[i - 1].mv[0][1] } if my > 0 { cands[3] = self.mbs[i - self.mbw].mv[0][2] }
            let (mv, c) = self.search(0, mx, my, 0, 0, 16, mvp, &cands, lam);
            m.kind = Kind::P16; m.mv[0] = [mv; 4]; satd_inter = c + (lam >> 4);
            if c as f32 > 4. * lam as f32 {
                let mut t = m; let mut tot = (lam * 6) >> 4;
                for b in 0..4 {
                    let p = self.mvp(0, mx, my, b, &t); let prev = if b > 0 { t.mv[0][b - 1] } else { mv };
                    let (v, c) = self.search(0, mx, my, (b & 1) * 8, (b >> 1) * 8, 8, p, &[mv, p, prev], lam);
                    t.mv[0][b] = v; tot += c; if tot >= satd_inter { break }
                }
                if tot < satd_inter { satd_inter = tot; m.kind = Kind::P8; m.mv = t.mv }
            }
            if !(m.kind == Kind::P16 && coded == Some(mv)) {
                self.predict(mx, my, &m, &mut pred, &mut puv);
                self.code_inter(sy, suv, &pred, &puv, qp, &mut m, &mut lev);
            }
            self.recon_inter(o, oc, &pred, &puv, qp, &m, &lev); self.prune(o, sy, &pred, qp, &mut m, &lev);
            let mvb: u32 = if m.kind == Kind::P16 { mv_bits((mv[0] - mvp[0]) as i32) + mv_bits((mv[1] - mvp[1]) as i32) } else { 20 };
            inter = self.err(sy, suv, sw, o, oc) + lam2 * (bits(&m, &lev) + 3. + mvb as f32);
            if skip < f32::MAX && skip <= inter {
                copy(&mut self.y[o..], ls, &spred, 16, 16, 16); for k in 0..2 { copy(&mut self.uv[k][oc..], cs, &spuv[k], 8, 8, 8) }
                m.kind = Kind::Skip; m.mv[0] = [smv; 4]; m.cbp = 0; m.nz = 0; m.t8 = false; inter = skip;
            }
        }
        self.finish_mb(mx, my, m, lev, inter, satd_inter, c16);
    }
    /// Try intra coding where motion did badly, then write the macroblock.
    fn finish_mb(&mut self, mx: usize, my: usize, mut m: Mb, mut lev: Lev, inter: f32, satd_inter: u32, c16: (u32, u8)) {
        let i = my * self.mbw + mx; let sw = self.src.w; let py = self.my0 + my; let (ls, cs) = (self.ls, self.cs); let (so, sc) = (py * 16 * sw + mx * 16, py * 8 * (sw / 2) + mx * 8);
        let (o, oc) = (my * 16 * ls + PAD + mx * 16, my * 8 * cs + CPAD + mx * 8); let src = self.src; let sy = &src.y[so..]; let suv = [&src.u[sc..], &src.v[sc..]];
        let qp = m.qp as i32; let lam = lambda(qp); let lam2 = lambda2(qp);
        if self.intra || inter > 30. * lam2 {
            let (mut ky, mut kuv, km, kl) = ([0u8; 256], [[0u8; 64]; 2], m, Lev { ..lev });
            if !self.intra { copy(&mut ky, 16, &self.y[o..], ls, 16, 16); for k in 0..2 { copy(&mut kuv[k], 8, &self.uv[k][oc..], cs, 8, 8) } }
            let limit = if self.intra || inter > 300. * lam2 { u32::MAX } else { satd_inter.saturating_mul(2) };
            let found = self.intra_mb(mx, my, o, oc, sy, suv, qp, lam, limit, c16, &mut m, &mut lev);
            if !self.intra && (!found || self.err(sy, suv, sw, o, oc) + lam2 * (bits(&m, &lev) + 8.) >= inter) {
                m = km; lev = kl; copy(&mut self.y[o..], ls, &ky, 16, 16, 16); for k in 0..2 { copy(&mut self.uv[k][oc..], cs, &kuv[k], 8, 8, 8) }
            }
        }
        if m.kind == Kind::Skip { return self.put_skip(mx, my, m) }
        self.write_mb(mx, my, &mut m, &lev);
        self.mbs[i] = m;
    }
    /// Write a skipped macroblock; `m` holds its derived motion.
    fn put_skip(&mut self, mx: usize, my: usize, mut m: Mb) {
        m.kind = Kind::Skip; m.dir = 0; m.qp = self.last_qp as u8; m.nz = 0; m.cbp = 0; m.t8 = false; m.mvd = Default::default(); self.last_dqp = false;
        let c = if self.anchor { 11 } else { 24 } + self.skip_ctx(mx, my); self.cabac.bit(c, true); self.mbs[my * self.mbw + mx] = m;
    }
    fn macroblock_b(&mut self, mx: usize, my: usize) {
        let sw = self.src.w; let py = self.my0 + my; let (ls, cs) = (self.ls, self.cs); let (so, sc) = (py * 16 * sw + mx * 16, py * 8 * (sw / 2) + mx * 8);
        let (o, oc) = (my * 16 * ls + PAD + mx * 16, my * 8 * cs + CPAD + mx * 8); let src = self.src; let sy = &src.y[so..]; let suv = [&src.u[sc..], &src.v[sc..]];
        let qp = self.pick_qp(mx, my); let lam = lambda(qp); let lam2 = lambda2(qp); let i = my * self.mbw + mx;
        let mut lev = Lev { y: [[0; 16]; 16], ydc: [0; 16], c: [[0; 16]; 16], cdc: [[0; 4]; 2] };
        let mut d = Mb { qp: qp as u8, kind: Kind::Dir, ..Default::default() }; self.direct(mx, my, &mut d);
        let (mut dp, mut dpuv) = ([0u8; 256], [[0u8; 64]; 2]); let (mut skip, mut dsatd) = (f32::MAX, u32::MAX);
        let dok = (0..4).all(|b| (0..2).all(|l| d.uses[b] >> l & 1 == 0 || self.mv_ok(mx, my, d.mv[l][b])));
        let error = |p: &[u8; 256], uv: &[[u8; 64]; 2]| (ssd(sy, sw, p, 16, 16, 16) + ssd(suv[0], sw / 2, &uv[0], 8, 8, 8) + ssd(suv[1], sw / 2, &uv[1], 8, 8, 8)) as f32;
        if dok {
            self.predict(mx, my, &d, &mut dp, &mut dpuv); skip = error(&dp, &dpuv) + 0.5 * lam2;
            if skip < 150. * lam2 { let mut t = d; self.code_inter(sy, suv, &dp, &dpuv, qp, &mut t, &mut lev);
                if t.cbp == 0 { copy(&mut self.y[o..], ls, &dp, 16, 16, 16); for k in 0..2 { copy(&mut self.uv[k][oc..], cs, &dpuv[k], 8, 8, 8) } return self.put_skip(mx, my, d) } }
            dsatd = satd(sy, sw, &dp, 16, 16, 16) + (lam >> 4);
        }
        let mut m = d; let mut best = dsatd;
        if dsatd as f32 > 3. * lam as f32 {
            // Whole macroblock from the earlier picture, the later one, or the average of both.
            let e = Mb { qp: qp as u8, ..Default::default() }; let col = self.old[i].mv[0]; let mut v = [[0i16; 2]; 2]; let mut c = [0; 2]; let mut rate = [0; 2];
            let bits = |m: [i16; 2], p: [i16; 2]| (lam * (mv_bits((m[0] - p[0]) as i32) + mv_bits((m[1] - p[1]) as i32))) >> 4;
            for l in 0..2 {
                let p = self.mvp(l, mx, my, 4, &e); let sc = |v: [i16; 2]| v.map(|x| ((x as i32 * self.tscale[l]) >> 8) as i16); let mut cands = [p, sc(col[0]), sc(col[3]), d.mv[l][0], p, p];
                if mx > 0 { cands[4] = self.mbs[i - 1].mv[l][1] } if my > 0 { cands[5] = self.mbs[i - self.mbw].mv[l][2] }
                (v[l], c[l]) = self.search(l, mx, my, 0, 0, 16, p, &cands, lam); rate[l] = bits(v[l], p);
            }
            let whole = |u: u8| Mb { kind: Kind::P16, uses: [u; 4], mv: [if u & 1 != 0 { [v[0]; 4] } else { [[0; 2]; 4] }, if u & 2 != 0 { [v[1]; 4] } else { [[0; 2]; 4] }], ..e };
            for l in 0..2 { let k = c[l] + ((lam * 3) >> 4); if k < best { best = k; m = whole(1 << l) } }
            let px = (mx * 16, py * 16); let mut t = [0; 256]; let mut a = [0; 256]; let (p, st) = self.luma(0, px.0, px.1, v[0], 16, 16, &mut t); copy(&mut a, 16, p, st, 16, 16);
            let mut t = [0; 256]; let (p, st) = self.luma(1, px.0, px.1, v[1], 16, 16, &mut t); blend(self.late, &mut a, 16, p, st, 16, 16);
            let k = satd(sy, sw, &a, 16, 16, 16) + rate[0] + rate[1] + ((lam * 5) >> 4); if k < best { best = k; m = whole(3) }
            if !self.fast && best as f32 > 6. * lam as f32 {
                let mut t = Mb { kind: Kind::P8, ..e }; let mut tot = (lam * 6) >> 4;
                for b in 0..4 { let (x, y) = (b & 1, b >> 1); let s = &sy[y * 8 * sw + x * 8..]; let mut q = (u32::MAX, 0u8, [[0i16; 2]; 2], false);
                    if dok { q = (satd(s, sw, &dp[y * 128 + x * 8..], 16, 8, 8) + (lam >> 4), d.uses[b], [d.mv[0][b], d.mv[1][b]], true) }
                    if q.0 as f32 > 2. * lam as f32 {
                        let mut w = [[0i16; 2]; 2]; let mut r = [0; 2];
                        for l in 0..2 { let p = self.mvp(l, mx, my, b, &t); let (z, k) = self.search(l, mx, my, x * 8, y * 8, 8, p, &[v[l], p, d.mv[l][b]], lam); w[l] = z; r[l] = bits(z, p);
                            let k = k + ((lam * 3) >> 4); if k < q.0 { q = (k, 1 << l, [if l == 0 { z } else { [0; 2] }, if l == 1 { z } else { [0; 2] }], false) } }
                        let (bx, by) = (px.0 + x * 8, px.1 + y * 8); let mut f = [0; 256]; let mut a = [0; 256]; let (p, st) = self.luma(0, bx, by, w[0], 8, 8, &mut f); copy(&mut a, 16, p, st, 8, 8);
                        let mut f = [0; 256]; let (p, st) = self.luma(1, bx, by, w[1], 8, 8, &mut f); blend(self.late, &mut a, 16, p, st, 8, 8);
                        let k = satd(s, sw, &a, 16, 8, 8) + r[0] + r[1] + ((lam * 5) >> 4); if k < q.0 { q = (k, 3, w, false) }
                    }
                    t.uses[b] = q.1; t.mv[0][b] = q.2[0]; t.mv[1][b] = q.2[1]; if q.3 { t.dir |= 1 << b } tot += q.0; if tot >= best { break }
                }
                if tot < best && t.dir != 15 { best = tot; m = t }
            }
        }
        // Code the winner, and the derived motion too when it came close; keep the cheaper in error + bits.
        let mut won: Option<(f32, Mb, Lev)> = None; let close = m.kind != Kind::Dir && dok && (dsatd as f32) < best as f32 * 1.25;
        for m0 in [Some(m), close.then_some(d)].into_iter().flatten() {
            let mut m = m0; let (mut p, mut uv) = (dp, dpuv); if m.kind != Kind::Dir { self.predict(mx, my, &m, &mut p, &mut uv) }
            self.code_inter(sy, suv, &p, &uv, qp, &mut m, &mut lev);
            self.recon_inter(o, oc, &p, &uv, qp, &m, &lev); self.prune(o, sy, &p, qp, &mut m, &lev); if m.kind == Kind::Dir && m.cbp == 0 { m.kind = Kind::Skip }
            let mvb = match m.kind { Kind::Skip => 0.5, Kind::Dir => 2., Kind::P16 => { let mut n = 4.; for l in 0..2 { if m.uses[0] >> l & 1 != 0 { let q = self.mvp(l, mx, my, 4, &Mb::default()); n += (mv_bits((m.mv[l][0][0] - q[0]) as i32) + mv_bits((m.mv[l][0][1] - q[1]) as i32)) as f32 } } n }, _ => 26. - 5. * m.dir.count_ones() as f32 };
            let c = self.err(sy, suv, sw, o, oc) + lam2 * (bits(&m, &lev) + mvb); if won.as_ref().is_none_or(|w| c < w.0) { won = Some((c, m, lev)) }
        }
        let (c, mut m, lev) = won.unwrap(); let mut inter = c;
        if skip <= c { m = Mb { kind: Kind::Skip, ..d }; inter = skip }
        if m.kind == Kind::Skip { copy(&mut self.y[o..], ls, &dp, 16, 16, 16); for k in 0..2 { copy(&mut self.uv[k][oc..], cs, &dpuv[k], 8, 8, 8) } }
        else if close { let (mut p, mut uv) = (dp, dpuv); if m.kind != Kind::Dir { self.predict(mx, my, &m, &mut p, &mut uv) } self.recon_inter(o, oc, &p, &uv, qp, &m, &lev) }
        let c16 = if inter > 70. * lam2 { self.intra16(mx, my, o, sy, 3) } else { (u32::MAX, 2) };
        self.finish_mb(mx, my, m, lev, inter, best, c16);
    }
    /// Squared error of the reconstructed macroblock.
    fn err(&self, sy: &[u8], suv: [&[u8]; 2], sw: usize, o: usize, oc: usize) -> f32 {
        (ssd(sy, sw, &self.y[o..], self.g.ls, 16, 16) + ssd(suv[0], sw / 2, &self.uv[0][oc..], self.g.cs, 8, 8) + ssd(suv[1], sw / 2, &self.uv[1][oc..], self.g.cs, 8, 8)) as f32
    }
    /// Cheapest of the first `n` 16x16 intra modes.
    fn intra16(&self, mx: usize, my: usize, o: usize, sy: &[u8], n: u8) -> (u32, u8) {
        let mut q = [0; 256]; let mut b = (u32::MAX, 2);
        for md in 0..n { if Self::intra_block(self.y, o, self.ls, 16, md, mx > 0, my > 0, false, &mut q) { let c = satd(sy, self.src.w, &q, 16, 16, 16); if c < b.0 { b = (c, md) } } }
        b
    }
    /// Choose, code and reconstruct an intra macroblock. False when none costs less than `limit`.
    fn intra_mb(&mut self, mx: usize, my: usize, o: usize, oc: usize, sy: &[u8], suv: [&[u8]; 2], qp: i32, lam: u32, limit: u32, c16: (u32, u8), m: &mut Mb, lev: &mut Lev) -> bool {
        let sw = self.src.w; let (left, top) = (mx > 0, my > 0); let mut keep = [0u8; 256];
        let c = c16.0.saturating_add((lam * 6) >> 4); let mut found = c < limit; let mut best = c.min(limit); let m16 = c16.1;
        if found { m.kind = Kind::I16 }
        let (mut modes, mut l, mut nz) = ([2; 16], [[0; 16]; 16], 0); let c = self.intra8(mx, my, qp, lam, best, &mut modes, &mut l, &mut nz);
        if c < best { best = c; found = true; m.kind = Kind::I4; m.t8 = true; m.i4 = modes; lev.y = l; m.nz = nz; copy(&mut keep, 16, &self.y[o..], self.g.ls, 16, 16) }
        if !found { return false }
        let (mut modes, mut l, mut nz) = ([2; 16], [[0; 16]; 16], 0);
        if (self.intra || !(m.kind == Kind::I4 && (best as f32) < 200. * lam as f32 && m.i4.iter().all(|&v| v < 3))) && self.intra4(mx, my, qp, lam, best, &mut modes, &mut l, &mut nz) < best { m.kind = Kind::I4; m.t8 = false; m.i4 = modes; lev.y = l; m.nz = nz }
        else if m.kind == Kind::I4 { copy(&mut self.y[o..], self.g.ls, &keep, 16, 16, 16) }
        m.mv = Default::default(); m.uses = [0; 4]; m.dir = 0;
        if m.kind == Kind::I4 { m.cbp = cbp_luma(m.nz) } else {
            let mut pred = [0; 256]; Self::intra_block(self.y, o, self.ls, 16, m16, left, top, false, &mut pred); m.i4[0] = m16;
            m.nz = 0; m.t8 = false; self.code_i16(sy, &pred, o, qp, m, lev);
        }
        let mut b = (u32::MAX, 0u8); let mut puv = [[0u8; 64]; 2];
        for (cm, md) in [2u8, 1, 0, 3].into_iter().enumerate() { let mut c = 0; let mut ok = true;
            for k in 0..2 { ok &= Self::intra_block(self.uv[k], oc, self.cs, 8, md, left, top, true, &mut puv[k]); if ok { c += satd(suv[k], sw / 2, &puv[k], 8, 8, 8) } }
            if ok && c + ((lam * cm as u32) >> 4) < b.0 { b = (c + ((lam * cm as u32) >> 4), cm as u8) } }
        m.cmode = b.1;
        for k in 0..2 { Self::intra_block(self.uv[k], oc, self.cs, 8, [2, 1, 0, 3][b.1 as usize], left, top, true, &mut puv[k]); }
        self.code_chroma(suv, &puv, qp, 85, m, lev);
        self.recon_chroma(oc, &puv, qp, m, lev);
        true
    }

    fn code_inter(&self, sy: &[u8], suv: [&[u8]; 2], pred: &[u8; 256], puv: &[[u8; 64]; 2], qp: i32, m: &mut Mb, lev: &mut Lev) {
        let (dz, d1, d2) = if self.anchor { (52, 2, 3) } else { (44, 2, 3) };
        residual8(sy, self.src.w, pred, 16, &mut lev.y); m.t8 = sa8d(&lev.y) < satd(sy, self.src.w, pred, 16, 16, 16);
        if m.t8 {
            fdct8(&mut lev.y); let (mut b8, two) = quant8(&mut lev.y, qp, dz); let mut total = 0;
            for b in 0..4 { if b8 >> b & 1 != 0 { let sc = if two >> b & 1 != 0 { 9 } else { score8(&lev.y, b) }; if sc < d1 { b8 &= !(1 << b) } else { total += sc } } }
            if total < d2 { b8 = 0 }
            m.nz = (0..4).filter(|b| b8 >> b & 1 != 0).map(|b| 0x33 << ((b & 1) * 2 + (b >> 1) * 8)).sum(); m.cbp = b8 as u8; m.t8 = b8 != 0;
            return self.code_chroma(suv, puv, qp, dz * 4 / 5, m, lev);
        }
        residual16(sy, self.src.w, pred, 16, &mut lev.y); fdct(&mut lev.y);
        let (mut nz, two) = quant(&mut lev.y, qp, dz, false);
        // Drop 8x8 groups that hold only a stray +-1: they cost more bits than they are worth.
        if nz != 0 {
            let mut total = 0;
            for b in 0..4 { let mask = 0x33u32 << ((b & 1) * 2 + (b >> 1) * 8); let mut sc = if nz & two & mask != 0 { 9 } else { 0 };
                if sc == 0 { for r in 0..16 { if nz & mask & 1 << r != 0 { sc += self.score(&lev.y, r, 0); } } }
                if sc < d1 { nz &= !mask } else { total += sc } }
            if total < d2 { nz = 0 }
        }
        m.nz = nz; m.cbp = cbp_luma(nz);
        self.code_chroma(suv, puv, qp, dz * 4 / 5, m, lev);
    }
    fn score(&self, c: &Soa, r: usize, from: usize) -> u32 {
        const DS: [u32; 16] = [3, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (mut s, mut run) = (0, 0);
        for i in from..16 { let v = c[ZZ[i]][r]; if v == 0 { run += 1 } else { if v.abs() > 1 { return 9 } s += DS[run]; run = 0 } } s
    }
    fn code_chroma(&self, s: [&[u8]; 2], p: &[[u8; 64]; 2], qp: i32, dz: i32, m: &mut Mb, lev: &mut Lev) {
        let q = QPC[qp as usize] as i32;
        residual_uv(s, self.src.w / 2, [&p[0], &p[1]], 8, &mut lev.c);
        for r in lev.c.iter_mut() { r[8..].fill(0) }
        fdct(&mut lev.c);
        let mut dc = 0;
        for k in 0..2 { let h = had2(std::array::from_fn(|i| lev.c[0][k * 4 + i] as i32));
            for i in 0..4 { lev.cdc[k][i] = quant_dc(h[i], q, dz) } if lev.cdc[k] != [0; 4] { dc |= 1 << (17 + k) } }
        let (mut ac, two) = quant(&mut lev.c, q, dz, true);
        if dz < 85 { for k in 0..2 { if two >> (k * 4) & 15 != 0 { continue } let sc: u32 = (0..4).filter(|i| ac >> (k * 4 + i) & 1 != 0).map(|i| self.score(&lev.c, k * 4 + i, 1)).sum(); if sc < 7 { ac &= !(15 << (k * 4)) } } }
        m.nz |= dc | ac << 19; m.cbp |= if ac != 0 { 32 } else if dc != 0 { 16 } else { 0 };
    }
    fn code_i16(&mut self, s: &[u8], pred: &[u8; 256], o: usize, qp: i32, m: &mut Mb, lev: &mut Lev) {
        residual16(s, self.src.w, pred, 16, &mut lev.y); fdct(&mut lev.y);
        let mut dc: [i32; 16] = std::array::from_fn(|i| lev.y[0][i] as i32); had4(&mut dc);
        for i in 0..16 { lev.ydc[i] = quant_dc((dc[i] + 1) >> 1, qp, 85) }
        if lev.ydc != [0; 16] { m.nz |= 1 << 16 }
        let (nz, _) = quant(&mut lev.y, qp, 85, true); m.nz |= nz; m.cbp = if nz != 0 { 15 } else { 0 };
        let mut c = lev.y; dequant(&mut c, qp); let mut d = lev.ydc.map(|v| v as i32); dequant_luma_dc(&mut d, qp);
        for i in 0..16 { c[0][i] = d[i] as i16 }
        idct(&mut c); add16(&mut self.y[o..], self.g.ls, pred, 16, &c);
    }
    fn recon_inter(&mut self, o: usize, oc: usize, pred: &[u8; 256], puv: &[[u8; 64]; 2], qp: i32, m: &Mb, lev: &Lev) {
        let nz = m.nz & 0xffff;
        if nz == 0 { copy(&mut self.y[o..], self.g.ls, pred, 16, 16, 16) } else if m.t8 {
            let mut c = lev.y; for b in 0..4 { if m.cbp >> b & 1 == 0 { for r in &mut c[b / 2 * 8..][..8] { r[(b & 1) * 8..][..8].fill(0) } } }
            dequant8(&mut c, qp); idct8(&mut c); add8(&mut self.y[o..], self.g.ls, pred, 16, &c);
        } else {
            let mut c = lev.y; if nz != 0xffff { for r in c.iter_mut() { for i in 0..16 { r[i] &= -((nz >> i & 1) as i16) } } }
            dequant(&mut c, qp); idct(&mut c); add16(&mut self.y[o..], self.g.ls, pred, 16, &c);
        }
        self.recon_chroma(oc, puv, qp, m, lev);
    }
    /// After reconstruction: take back the luma of every 8x8 block that costs more bits than its detail is worth.
    fn prune(&mut self, o: usize, sy: &[u8], pred: &[u8; 256], qp: i32, m: &mut Mb, lev: &Lev) {
        if m.cbp & 15 == 0 { return } let (sw, ls) = (self.src.w, self.ls); let lam2 = lambda2(qp); let w = weigh8(&lev.y, m.t8);
        for b in 0..4 { if m.cbp >> b & 1 == 0 { continue } let (x, y) = ((b & 1) * 8, (b >> 1) * 8); let (s, p, d) = (&sy[y * sw + x..], &pred[y * 16 + x..], o + y * ls + x);
            if ssd(s, sw, p, 16, 8, 8) as f32 <= ssd(s, sw, &self.y[d..], ls, 8, 8) as f32 + lam2 * price(w[b]) {
                copy(&mut self.y[d..], ls, p, 16, 8, 8); m.cbp &= !(1 << b); m.nz &= !(0x33 << ((b & 1) * 2 + (b >> 1) * 8)) } }
        if m.cbp & 15 == 0 { m.t8 = false }
    }
    fn recon_chroma(&mut self, oc: usize, puv: &[[u8; 64]; 2], qp: i32, m: &Mb, lev: &Lev) {
        if m.cbp >> 4 == 0 { for k in 0..2 { copy(&mut self.uv[k][oc..], self.g.cs, &puv[k], 8, 8, 8) } return }
        let q = QPC[qp as usize] as i32; let ac = m.nz >> 19; let mut c = lev.c;
        for r in c.iter_mut() { for i in 0..8 { r[i] &= -((ac >> i & 1) as i16) } }
        dequant(&mut c, q);
        for k in 0..2 { let d = dequant_chroma_dc(lev.cdc[k].map(|v| v as i32), q); for i in 0..4 { c[0][k * 4 + i] = d[i] as i16 } }
        idct(&mut c);
        for k in 0..2 { add_uv(&mut self.uv[k][oc..], self.g.cs, &puv[k], 8, &c, k) }
    }

    // ---- entropy coding -----------------------------------------------------------
    fn left(&self, mx: usize, my: usize) -> Option<&Mb> { (mx > 0).then(|| &self.mbs[my * self.mbw + mx - 1]) }
    fn above(&self, mx: usize, my: usize) -> Option<&Mb> { (my > 0).then(|| &self.mbs[(my - 1) * self.mbw + mx]) }
    fn skip_ctx(&self, mx: usize, my: usize) -> usize { let f = |m: Option<&Mb>| m.is_some_and(|m| m.kind != Kind::Skip) as usize; f(self.left(mx, my)) + f(self.above(mx, my)) }

    fn write_mb(&mut self, mx: usize, my: usize, m: &mut Mb, lev: &Lev) {
        let (l, a) = (self.left(mx, my).copied(), self.above(mx, my).copied()); let qp = m.qp as i32;
        if !self.intra {
            let c = if self.anchor { 11 } else { 24 } + self.skip_ctx(mx, my); self.cabac.bit(c, false);
            if self.anchor {
                self.cabac.bit(14, m.kind.intra());
                if !m.kind.intra() { self.cabac.bit(15, false); self.cabac.bit(16, m.kind == Kind::P8); if m.kind == Kind::P8 { for _ in 0..4 { self.cabac.bit(21, true) } } }
            } else {
                let f = |m: Option<Mb>| m.is_some_and(|m| !matches!(m.kind, Kind::Skip | Kind::Dir)) as usize; let c = &mut self.cabac; c.bit(27 + f(l) + f(a), m.kind != Kind::Dir);
                if m.kind == Kind::P16 && m.uses[0] < 3 { c.bit(30, false); c.bit(32, m.uses[0] == 2) }
                else if m.kind != Kind::Dir { let v = match m.kind { Kind::P16 => 0, Kind::P8 => 15, _ => 13 }; c.bit(30, true); for (i, k) in [31, 32, 32, 32].into_iter().enumerate() { c.bit(k, v >> (3 - i) & 1 != 0) } }
                if m.kind == Kind::P8 { for b in 0..4 { let on = m.dir >> b & 1 == 0; c.bit(36, on); if !on { continue }
                    let u = m.uses[b]; c.bit(37, u == 3); if u < 3 { c.bit(39, u == 2) } else { c.bit(38, false); c.bit(39, false); c.bit(39, false) } } }
            }
            if !m.kind.intra() && m.kind != Kind::Dir { let n = if m.kind == Kind::P8 { 4 } else { 1 };
                for t in 0..2 { let mut done = [[0u8; 2]; 4];
                    for b in 0..n { if m.uses[b] >> t & 1 == 0 || m.dir >> b & 1 != 0 { continue }
                        let p = self.mvp(t, mx, my, if n == 1 { 4 } else { b }, m); let z = [0u8; 2]; let (x, y) = (b & 1, b >> 1);
                        let na = if x > 0 { done[b - 1] } else { l.map_or(z, |l| l.mvd[t][b + 1]) }; let nb = if y > 0 { done[b - 2] } else { a.map_or(z, |a| a.mvd[t][b + 2]) };
                        let mut st = [0; 2]; for i in 0..2 { let d = (m.mv[t][b][i] - p[i]) as i32; self.write_mvd(40 + 7 * i, na[i] as u32 + nb[i] as u32, d); st[i] = d.unsigned_abs().min(100) as u8 }
                        if n == 1 { done = [st; 4] } else { done[b] = st }
                    }
                    m.mvd[t] = done;
                }
            }
        }
        if m.kind.intra() {
            let i4 = m.kind == Kind::I4;
            let base = if self.intra { let f = |m: Option<Mb>| m.is_some_and(|m| m.kind != Kind::I4) as usize; self.cabac.bit(3 + f(l) + f(a), !i4); 5 } else { let b = if self.anchor { 17 } else { 32 }; self.cabac.bit(b, !i4); b };
            if !i4 {
                let e = self.intra as usize; let ch = m.cbp >> 4; self.cabac.term0();
                self.cabac.bit(base + 1, m.cbp & 15 != 0); self.cabac.bit(base + 2, ch != 0); if ch != 0 { self.cabac.bit(base + 2 + e, ch == 2) }
                self.cabac.bit(base + 3 + e, m.i4[0] & 2 != 0); self.cabac.bit(base + 3 + 2 * e, m.i4[0] & 1 != 0);
            } else { let t = |m: Option<Mb>| m.is_some_and(|m| m.t8) as usize; self.cabac.bit(399 + t(l) + t(a), m.t8); for r in ZS { if m.t8 && r & 5 != 0 { continue }
                let p = self.pred_mode(mx, my, r, &m.i4); let v = m.i4[r]; self.cabac.bit(68, v == p);
                if v != p { let v = v - (v > p) as u8; for i in 0..3 { self.cabac.bit(69, v >> i & 1 != 0) } }
            } }
            let f = |m: Option<Mb>| m.is_some_and(|m| m.kind.intra() && m.cmode != 0) as usize;
            self.cabac.bit(64 + f(l) + f(a), m.cmode > 0);
            if m.cmode > 0 { self.cabac.bit(67, m.cmode > 1); if m.cmode > 1 { self.cabac.bit(67, m.cmode > 2) } }
        }
        if m.kind != Kind::I16 {
            let (lc, ac) = (l.map_or(15, |l| l.cbp), a.map_or(15, |a| a.cbp)); let c = m.cbp;
            for b in 0..4 {
                let na = if b & 1 != 0 { c >> (b - 1) } else { lc >> (b + 1) } & 1; let nb = if b & 2 != 0 { c >> (b - 2) } else { ac >> (b + 2) } & 1;
                self.cabac.bit(73 + (na ^ 1) as usize + 2 * (nb ^ 1) as usize, c >> b & 1 != 0);
            }
            let (lc, ac, c) = (lc >> 4, ac >> 4, c >> 4);
            self.cabac.bit(77 + (lc != 0) as usize + 2 * (ac != 0) as usize, c != 0);
            if c != 0 { self.cabac.bit(81 + (lc == 2) as usize + 2 * (ac == 2) as usize, c == 2) }
        }
        if m.cbp & 15 != 0 && !m.kind.intra() { let t = |m: Option<Mb>| m.is_some_and(|m| m.t8) as usize; self.cabac.bit(399 + t(l) + t(a), m.t8) }
        if m.cbp == 0 && m.kind != Kind::I16 { m.qp = self.last_qp as u8; self.last_dqp = false; return }
        let d = qp - self.last_qp; let mut v = if d > 0 { 2 * d - 1 } else { -2 * d }; let mut c = self.last_dqp as usize;
        while v > 0 { self.cabac.bit(60 + c, true); c = 2 + (c >> 1); v -= 1 } self.cabac.bit(60 + c, false);
        self.last_dqp = d != 0; self.last_qp = qp;
        // Residual. Coded-block flags of missing neighbours count as 1 for intra, 0 for inter.
        let none = if m.kind.intra() { !0u32 } else { 0 }; let (ln, an, nz) = (l.map_or(none, |l| l.nz), a.map_or(none, |a| a.nz), m.nz);
        let bit = |w: u32, b: usize| (w >> b & 1) as usize;
        let i16k = m.kind == Kind::I16;
        if i16k { let z: [i16; 16] = std::array::from_fn(|i| lev.ydc[ZZ[i]]); self.block::<16>(0, bit(ln, 16) + 2 * bit(an, 16), &z, bit(nz, 16) != 0) }
        if m.t8 { for b in 0..4 { if m.cbp >> b & 1 != 0 { self.block8(&lev.y, b) } } }
        else { for (n, r) in ZS.into_iter().enumerate() { if m.cbp >> (n >> 2) & 1 != 0 {
            let cx = if r & 3 > 0 { bit(nz, r - 1) } else { bit(ln, r + 3) } + 2 * if r > 3 { bit(nz, r - 4) } else { bit(an, r + 12) };
            let on = bit(nz, r) != 0; let mut z = [0i16; 16]; let f = i16k as usize;
            if on { for i in f..16 { z[i - f] = lev.y[ZZ[i]][r] } }
            if i16k { self.block::<15>(1, cx, &z, on) } else { self.block::<16>(2, cx, &z, on) }
        } } }
        if m.cbp >> 4 != 0 { for k in 0..2 { let mut z = [0; 16]; z[..4].copy_from_slice(&lev.cdc[k]); self.block::<4>(3, bit(ln, 17 + k) + 2 * bit(an, 17 + k), &z, bit(nz, 17 + k) != 0) } }
        if m.cbp >> 4 == 2 { for k in 0..2 { for r in 0..4 { let o = 19 + k * 4;
            let cx = if r & 1 > 0 { bit(nz, o + r - 1) } else { bit(ln, o + r + 1) } + 2 * if r > 1 { bit(nz, o + r - 2) } else { bit(an, o + r + 2) };
            let on = bit(nz, o + r) != 0; let mut z = [0; 16]; if on { for i in 0..15 { z[i] = lev.c[ZZ[i + 1]][k * 4 + r] } }
            self.block::<15>(4, cx, &z, on);
        } } }
    }

    fn write_mvd(&mut self, base: usize, sum: u32, d: i32) {
        let c = &mut self.cabac; let v = d.unsigned_abs();
        c.bit(base + (sum > 2) as usize + (sum > 32) as usize, v != 0); if v == 0 { return }
        let mut x = base + 3;
        for i in 1..9 { c.bit(x, v > i); if v <= i { break } if i < 4 { x += 1 } }
        if v >= 9 { let (mut r, mut k) = (v - 9, 3); while r >= 1 << k { c.bypass(true); r -= 1 << k; k += 1 } c.bypass(false); while k > 0 { k -= 1; c.bypass(r >> k & 1 != 0) } }
        c.bypass(d < 0);
    }

    /// Code one residual block of `N` coefficients in scan order (`z` is padded to 16).
    #[inline(never)]
    fn block<const N: usize>(&mut self, cat: usize, cx: usize, z: &[i16; 16], on: bool) {
        self.cabac.bit(85 + cat * 4 + cx, on); if !on { return }
        const SIG: [usize; 5] = [0, 15, 29, 44, 47]; const ABS: [usize; 5] = [0, 10, 20, 30, 39];
        let c = &mut self.cabac; let nz = nonzero(z); let last = 31 - nz.leading_zeros() as usize; let (s, dc) = (SIG[cat], cat == 3);
        for i in 0..=last {
            if i == N - 1 { break }
            let x = s + if dc { i.min(2) } else { i }; let on = nz >> i & 1 != 0;
            c.bit(105 + x, on); if on { c.bit(166 + x, i == last) }
        }
        Self::levels(c, 227 + ABS[cat], 4 - dc as usize, nz as u64, |i| z[i & 15]);
    }
    /// Code the luma levels of 8x8 block `b`.
    #[inline(never)]
    fn block8(&mut self, y: &Soa, b: usize) {
        const SIG: [u8; 63] = [0,1,2,3,4,5,5,4,4,3,3,4,4,4,5,5,4,4,4,4,3,3,6,7,7,7,8,9,10,9,8,7,7,6,11,12,13,11,6,7,8,9,14,10,9,8,6,11,12,13,11,6,9,14,10,9,11,12,13,11,14,10,12];
        const LAST: [u8; 63] = [0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7,8,8,8];
        let z = scan8(y, b); let mut nz = 0u64; for i in 0..64 { nz |= ((z[i] != 0) as u64) << i }
        let last = 63 - nz.leading_zeros() as usize; let c = &mut self.cabac;
        for i in 0..=last { if i == 63 { break } let on = nz >> i & 1 != 0; c.bit(402 + SIG[i] as usize, on); if on { c.bit(417 + LAST[i] as usize, i == last) } }
        Self::levels(c, 426, 4, nz, |i| z[i & 63]);
    }
    #[inline(always)]
    fn levels(c: &mut Cabac, a: usize, top: usize, mut nz: u64, z: impl Fn(usize) -> i16) {
        let (mut one, mut gt) = (0usize, 0usize);
        while nz != 0 {
            let i = 63 - nz.leading_zeros(); nz ^= 1 << i;
            let v = z(i as usize); let m = v.unsigned_abs() as u32 - 1;
            c.bit(a + if gt > 0 { 0 } else { (1 + one).min(4) }, m > 0);
            if m > 0 {
                let x = a + 5 + gt.min(top);
                for _ in 1..m.min(14) { c.bit(x, true) } if m < 14 { c.bit(x, false) } else {
                    let (mut r, mut k) = (m - 14, 0); while r >= 1 << k { c.bypass(true); r -= 1 << k; k += 1 } c.bypass(false); while k > 0 { k -= 1; c.bypass(r >> k & 1 != 0) }
                }
                gt += 1;
            } else { one += 1 }
            c.bypass(v < 0);
        }
    }

    // ---- deblocking ---------------------------------------------------------------
    fn deblock(&mut self) {
        let (ls, cs) = (self.ls, self.cs);
        for my in 0..self.rows { for mx in 0..self.mbw {
            let m = self.mbs[my * self.mbw + mx];
            let (o, oc) = (my * 16 * ls + PAD + mx * 16, my * 8 * cs + CPAD + mx * 8);
            for dir in 0..2 {
                let nb = if dir == 0 { self.left(mx, my) } else { self.above(mx, my) }.copied();
                for e in 0..4 {
                    if e == 0 && nb.is_none() || e & 1 == 1 && m.t8 { continue }
                    let p = if e == 0 { nb.unwrap() } else { m };
                    let mut bs = [0u8; 4];
                    if m.kind.intra() || p.kind.intra() { bs = [if e == 0 { 4 } else { 3 }; 4] }
                    else if e > 0 && m.nz & 0xffff == 0 && (e & 1 == 1 || self.anchor && m.kind != Kind::P8) { continue }
                    else { for i in 0..4 {
                        let at = |e: usize| if dir == 0 { i * 4 + e } else { e * 4 + i };
                        let (q, pb) = (at(e), at((e + 3) & 3)); let b8 = |r: usize| (r >> 1 & 1) + (r >> 3) * 2;
                        bs[i] = if (m.nz >> q | p.nz >> pb) & 1 != 0 { 2 } else {
                            let (i, j) = (b8(q), b8(pb)); (m.uses[i] != p.uses[j] || (0..2).any(|l| { let (a, b) = (m.mv[l][i], p.mv[l][j]); (a[0] - b[0]).abs() >= 4 || (a[1] - b[1]).abs() >= 4 })) as u8 };
                    } }
                    if bs == [0; 4] { continue }
                    let (across, along) = if dir == 0 { (1, ls) } else { (ls, 1) };
                    edge_luma(self.y, o + e * 4 * across, across, along, (m.qp as usize + p.qp as usize + 1) >> 1, &bs);
                    if e & 1 == 0 {
                        let (across, along) = if dir == 0 { (1, cs) } else { (cs, 1) };
                        let q = (QPC[m.qp as usize] as usize + QPC[p.qp as usize] as usize + 1) >> 1;
                        for k in 0..2 { edge_chroma(self.uv[k], oc + e * 2 * across, across, along, q, &bs) }
                    }
                }
            }
        } }
    }
}

/// Levels of 8x8 block `b` in scan order.
#[inline(always)]
fn scan8(y: &Soa, b: usize) -> [i16; 64] { let f = y.as_flattened(); let at = (b >> 1) * 128 + (b & 1) * 8; std::array::from_fn(|i| { let p = ZZ8[i] as usize; f[(at + (p >> 3) * 16 + (p & 7)) & 255] }) }
fn score8(y: &Soa, b: usize) -> u32 { let (mut s, mut run) = (0, 0u32); for v in scan8(y, b) { if v == 0 { run += 1 } else { s += match run { 0..=3 => 3, 4..=11 => 2, 12..=23 => 1, _ => 0 }; run = 0 } } s }
/// Rough size of the coded levels in bits.
fn bits(m: &Mb, lev: &Lev) -> f32 {
    let mut n = 0.; if m.nz & 0x1ffff != 0 { let w = weigh8(&lev.y, m.t8); for b in 0..4 { if m.cbp >> b & 1 != 0 { n += price(w[b]) } } }
    if m.kind == Kind::I16 { n += 10. + 4. * lev.ydc.iter().filter(|v| **v != 0).count() as f32 } if m.cbp >> 4 != 0 { n += price(weigh(&lev.c)) + 4. * lev.cdc.iter().flatten().filter(|v| **v != 0).count() as f32 } n
}
fn cbp_luma(nz: u32) -> u8 { (0..4).filter(|b| nz & 0x33 << ((b & 1) * 2 + (b >> 1) * 8) != 0).map(|b| 1 << b).sum() }

type L<const N: usize> = [i16; N];
#[inline(always)] fn lanes<const N: usize>(f: impl Fn(usize) -> i16) -> L<N> { let mut o = [0; N]; for i in 0..N { o[i] = f(i) } o }
#[inline(always)] fn sel(m: i16, a: i16, b: i16) -> i16 { (a & m) | (b & !m) }

/// Which lanes to filter: all ones or zero.
#[inline(always)]
fn active<const N: usize>(p1: &L<N>, p0: &L<N>, q0: &L<N>, q1: &L<N>, qp: usize, bs: &[u8; 4]) -> Option<L<N>> {
    let (al, be) = (ALPHA[qp] as i16, BETA[qp] as i16); let b: L<N> = lanes(|i| -((bs[i * 4 / N] != 0) as i16));
    let m: L<N> = lanes(|i| b[i] & -(((p0[i] - q0[i]).abs() < al) as i16) & -(((p1[i] - p0[i]).abs() < be) as i16) & -(((q1[i] - q0[i]).abs() < be) as i16));
    let mut any = 0; for v in m { any |= v } (any != 0).then_some(m)
}

/// Filter one 16-pixel luma edge. `ac` steps across the edge, `al` along it.
#[inline(always)]
fn edge_luma(p: &mut [u8], o: usize, ac: usize, al: usize, qp: usize, bs: &[u8; 4]) {
    if ALPHA[qp] == 0 || BETA[qp] == 0 { return }
    let mut c = [[0u8; 16]; 8]; let at = o - 4 * ac;
    if al == 1 { for k in 0..8 { c[k].copy_from_slice(&p[at + k * ac..][..16]) } } else { load_cols(&p[at..], al, &mut c) }
    let [p3, p2, p1, p0, q0, q1, q2, q3]: [L<16>; 8] = std::array::from_fn(|k| lanes(|i| c[k][i] as i16));
    let Some(m) = active(&p1, &p0, &q0, &q1, qp, bs) else { return };
    let be = BETA[qp] as i16;
    let ap: L<16> = lanes(|i| m[i] & -(((p2[i] - p0[i]).abs() < be) as i16)); let aq: L<16> = lanes(|i| m[i] & -(((q2[i] - q0[i]).abs() < be) as i16));
    let mut put = |k: usize, v: L<16>| for i in 0..16 { c[k][i] = v[i] as u8 };
    if bs[0] < 4 {
        let t: [i16; 4] = bs.map(|b| if b > 0 { TC0[qp][b as usize - 1] as i16 } else { 0 }); let t0: L<16> = lanes(|i| t[i / 4]);
        let d: L<16> = lanes(|i| { let tc = t0[i] - ap[i] - aq[i]; ((((q0[i] - p0[i]) << 2) + (p1[i] - q1[i]) + 4) >> 3).max(-tc).min(tc) & m[i] });
        let avg: L<16> = lanes(|i| (p0[i] + q0[i] + 1) >> 1);
        put(2, lanes(|i| p1[i] + (((p2[i] + avg[i] - 2 * p1[i]) >> 1).max(-t0[i]).min(t0[i]) & ap[i])));
        put(5, lanes(|i| q1[i] + (((q2[i] + avg[i] - 2 * q1[i]) >> 1).max(-t0[i]).min(t0[i]) & aq[i])));
        put(3, lanes(|i| (p0[i] + d[i]).max(0).min(255))); put(4, lanes(|i| (q0[i] - d[i]).max(0).min(255)));
    } else {
        let lim = (ALPHA[qp] as i16 >> 2) + 2; let st: L<16> = lanes(|i| -(((p0[i] - q0[i]).abs() < lim) as i16));
        let (ap, aq): (L<16>, L<16>) = (lanes(|i| ap[i] & st[i]), lanes(|i| aq[i] & st[i]));
        put(3, lanes(|i| sel(ap[i], (p2[i] + 2 * (p1[i] + p0[i] + q0[i]) + q1[i] + 4) >> 3, sel(m[i], (2 * p1[i] + p0[i] + q1[i] + 2) >> 2, p0[i]))));
        put(2, lanes(|i| sel(ap[i], (p2[i] + p1[i] + p0[i] + q0[i] + 2) >> 2, p1[i])));
        put(1, lanes(|i| sel(ap[i], (2 * p3[i] + 3 * p2[i] + p1[i] + p0[i] + q0[i] + 4) >> 3, p2[i])));
        put(4, lanes(|i| sel(aq[i], (p1[i] + 2 * (p0[i] + q0[i] + q1[i]) + q2[i] + 4) >> 3, sel(m[i], (2 * q1[i] + q0[i] + p1[i] + 2) >> 2, q0[i]))));
        put(5, lanes(|i| sel(aq[i], (p0[i] + q0[i] + q1[i] + q2[i] + 2) >> 2, q1[i])));
        put(6, lanes(|i| sel(aq[i], (2 * q3[i] + 3 * q2[i] + q1[i] + q0[i] + p0[i] + 4) >> 3, q2[i])));
    }
    if al == 1 { for k in 1..7 { p[at + k * ac..][..16].copy_from_slice(&c[k]) } } else { store_cols(&mut p[at..], al, &c) }
}
/// Filter one 8-pixel chroma edge.
#[inline(always)]
fn edge_chroma(p: &mut [u8], o: usize, ac: usize, al: usize, qp: usize, bs: &[u8; 4]) {
    if ALPHA[qp] == 0 || BETA[qp] == 0 { return }
    let at = o - 2 * ac; let [p1, p0, q0, q1]: [L<8>; 4] = if al == 1 { std::array::from_fn(|k| { let r = &p[at + k * ac..][..8]; lanes(|i| r[i] as i16) }) }
        else { let mut c = [[0i16; 8]; 4]; for i in 0..8 { let r = &p[at + i * al..][..4]; for k in 0..4 { c[k][i] = r[k] as i16 } } c };
    let Some(m) = active(&p1, &p0, &q0, &q1, qp, bs) else { return };
    let (a, b): (L<8>, L<8>) = if bs[0] < 4 {
        let t: L<8> = lanes(|i| if bs[i / 2] > 0 { TC0[qp][bs[i / 2] as usize - 1] as i16 + 1 } else { 0 });
        let d: L<8> = lanes(|i| ((((q0[i] - p0[i]) << 2) + (p1[i] - q1[i]) + 4) >> 3).max(-t[i]).min(t[i]) & m[i]);
        (lanes(|i| (p0[i] + d[i]).max(0).min(255)), lanes(|i| (q0[i] - d[i]).max(0).min(255)))
    } else { (lanes(|i| sel(m[i], (2 * p1[i] + p0[i] + q1[i] + 2) >> 2, p0[i])), lanes(|i| sel(m[i], (2 * q1[i] + q0[i] + p1[i] + 2) >> 2, q0[i]))) };
    if al == 1 { let r = &mut p[o - ac..][..8]; for i in 0..8 { r[i] = a[i] as u8 } let r = &mut p[o..][..8]; for i in 0..8 { r[i] = b[i] as u8 } }
    else { for i in 0..8 { let r = &mut p[at + 1 + i * al..][..2]; r[0] = a[i] as u8; r[1] = b[i] as u8 } }
}

/// 4x4 and 8x8 intra prediction. `e` = left (bottom to top), corner, top (2N samples).
fn pred4(e: &[i32; 13], mode: u8, left: bool, top: bool) -> [u8; 16] { predn::<4, 13, 16>(e, mode, left, top) }
fn pred8(e: &[i32; 25], mode: u8, left: bool, top: bool) -> [u8; 64] { predn::<8, 25, 64>(e, mode, left, top) }
#[inline(always)]
fn predn<const N: usize, const E: usize, const A: usize>(e: &[i32; E], mode: u8, left: bool, top: bool) -> [u8; A] {
    let mut o = [0u8; A]; let k = N as isize;
    let t = |i: usize| e[N + 1 + i]; let l = |i: usize| e[N - 1 - i];
    let f3 = |a: i32, b: i32, c: i32| ((a + 2 * b + c + 2) >> 2) as u8; let f2 = |a: i32, b: i32| ((a + b + 1) >> 1) as u8;
    // `c(i)`: 3-tap filter centred on the unrolled border at index i
    let c = |i: isize| { let i = i as usize; f3(e[i - 1], e[i], e[i + 1]) }; let n = N as i32;
    let dc = match (left, top) { (true, true) => ((0..N).map(|i| t(i) + l(i)).sum::<i32>() + n) / (2 * n), (true, false) => ((0..N).map(l).sum::<i32>() + n / 2) / n, (false, true) => ((0..N).map(t).sum::<i32>() + n / 2) / n, _ => 128 } as u8;
    let mut fill = |f: &dyn Fn(usize, usize, isize, isize) -> u8| for y in 0..N { for x in 0..N { o[y * N + x] = f(x, y, x as isize, y as isize) } };
    match mode {
        0 => fill(&|x, _, _, _| t(x) as u8), 1 => fill(&|_, y, _, _| l(y) as u8), 2 => fill(&|_, _, _, _| dc),
        3 => fill(&|x, y, _, _| if x + y == 2 * N - 2 { f3(t(2 * N - 2), t(2 * N - 1), t(2 * N - 1)) } else { f3(t(x + y), t(x + y + 1), t(x + y + 2)) }),
        4 => fill(&|_, _, x, y| c(k + x - y)),
        5 => fill(&|_, _, x, y| { let z = 2 * x - y; if z < -1 { c(k + 1 + z) } else if z == -1 { c(k) } else if z & 1 == 0 { let i = (k + x - (y >> 1)) as usize; f2(e[i], e[i + 1]) } else { c(k + x - (y >> 1)) } }),
        6 => fill(&|_, _, x, y| { let z = 2 * y - x; if z < -1 { c(k - 1 - z) } else if z == -1 { c(k) } else if z & 1 == 0 { let i = (k - (y - (x >> 1))) as usize; f2(e[i], e[i - 1]) } else { c(k - (y - (x >> 1))) } }),
        7 => fill(&|x, y, _, _| { let i = x + (y >> 1); if y & 1 == 0 { f2(t(i), t(i + 1)) } else { f3(t(i), t(i + 1), t(i + 2)) } }),
        _ => fill(&|x, y, _, _| { let z = x + 2 * y; let i = y + (x >> 1); let m = 2 * N - 3; if z > m { l(N - 1) as u8 } else if z == m { f3(l(N - 2), l(N - 1), l(N - 1)) } else if z & 1 == 0 { f2(l(i), l(i + 1)) } else { f3(l(i), l(i + 1), l(i + 2)) } }),
    }
    o
}
/// Largest pixel error that ordinary quantization leaves at this quantizer.
/// Rough cost in bits of `n.0` non-zero levels whose magnitudes add up to `n.1` (fitted to real streams).
fn price(n: (u32, u32)) -> f32 { if n.0 == 0 { 0. } else { 4. + 5.4 * n.0 as f32 + 1.4 * (n.1 - n.0) as f32 } }
/// Price of one bit in SATD (1/16 units) and in squared error.
fn lambda(qp: i32) -> u32 { (4. * 2f32.powf(qp as f32 / 6.)) as u32 }
fn lambda2(qp: i32) -> f32 { 0.9 * 2f32.powf((qp - 12) as f32 / 3.) }
