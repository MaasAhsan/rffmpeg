//! CABAC arithmetic encoder (H.264 clause 9.3.4).
use crate::tables::*;

pub struct Cabac { low: u64, range: u32, queue: i32, outstanding: u32, pub out: Vec<u8>, pub ctx: [u8; 512] }

impl Cabac {
    pub fn new(qp: i32, intra: bool) -> Self {
        let init = if intra { &CTX_I } else { &CTX_P };
        let mut ctx = [0u8; 512];
        for (c, &(m, n)) in ctx.iter_mut().zip(init.iter()) {
            let pre = (((m as i32 * qp) >> 4) + n as i32).clamp(1, 126);
            *c = if pre <= 63 { (63 - pre) << 1 } else { ((pre - 64) << 1) | 1 } as u8;
        }
        Cabac { low: 0, range: 0x1fe, queue: -9, outstanding: 0, out: Vec::with_capacity(1 << 16), ctx }
    }
    #[inline(always)]
    fn put(&mut self) {
        if self.queue >= 0 { self.put_slow() }
    }
    #[inline]
    fn put_slow(&mut self) {
        let out = (self.low >> (self.queue + 10)) as u32;
        self.low &= (0x400u64 << self.queue) - 1;
        self.queue -= 8;
        if out & 0xff == 0xff { self.outstanding += 1; return; }
        let carry = out >> 8;
        if carry != 0 { if let Some(l) = self.out.last_mut() { *l = l.wrapping_add(1) } }
        while self.outstanding > 0 { self.out.push((carry as u8).wrapping_sub(1)); self.outstanding -= 1; }
        self.out.push(out as u8);
    }
    #[inline(always)]
    pub fn bit(&mut self, c: usize, b: bool) {
        let c = &mut self.ctx[c & 511]; let s = *c as usize & 127;
        let rlps = LPS[s >> 1][(self.range >> 6) as usize & 3] as u32;
        let rmps = self.range - rlps; let lps = b as usize != s & 1;
        // Written as arithmetic so the compiler keeps it branch-free: the outcome is close to random.
        let m = (lps as u64).wrapping_neg();
        self.low += rmps as u64 & m; self.range = rmps ^ ((rmps ^ rlps) & m as u32);
        *c = TRANS[s][lps as usize];
        let sh = self.range.leading_zeros() as i32 - 23;
        self.range <<= sh; self.low <<= sh; self.queue += sh;
        self.put();
    }
    #[inline(always)]
    pub fn bypass(&mut self, b: bool) {
        self.low = (self.low << 1) + if b { self.range as u64 } else { 0 };
        self.queue += 1;
        self.put();
    }
    /// end_of_slice / I_PCM terminate bin with value 0.
    pub fn term0(&mut self) {
        self.range -= 2;
        let sh = self.range.leading_zeros() as i32 - 23;
        self.range <<= sh; self.low <<= sh; self.queue += sh;
        self.put();
    }
    /// Terminate bin with value 1, flush, and write the RBSP stop bit.
    pub fn finish(mut self) -> Vec<u8> {
        self.low += self.range as u64 - 2;
        self.low <<= 7; self.queue += 7; self.put();
        self.low = (self.low & !0x7f) | 0x80;
        self.low <<= 3; self.queue += 3; self.put();
        if self.queue > -8 { let s = -self.queue; self.low <<= s; self.queue = 0; self.put(); }
        while self.outstanding > 0 { self.out.push(0xff); self.outstanding -= 1; }
        self.out
    }
}

/// Plain bit writer for headers.
#[derive(Default)]
pub struct Bits { pub out: Vec<u8>, acc: u64, n: u32 }
impl Bits {
    pub fn u(&mut self, n: u32, v: u32) {
        for i in (0..n).rev() {
            self.acc = self.acc << 1 | (v >> i & 1) as u64; self.n += 1;
            if self.n == 8 { self.out.push(self.acc as u8); self.n = 0; self.acc = 0; }
        }
    }
    pub fn ue(&mut self, v: u32) { let l = 32 - (v + 1).leading_zeros(); self.u(l - 1, 0); self.u(l, v + 1); }
    pub fn se(&mut self, v: i32) { self.ue(if v > 0 { 2 * v - 1 } else { -2 * v } as u32) }
    pub fn align(&mut self, one: bool) { while self.n != 0 { self.u(1, one as u32) } }
}
