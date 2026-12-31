//! Minimal MP4 writer (one video track) and a reader for joining files without re-encoding.
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Sample { pub size: u32, pub dur: u32, pub cts: i32, pub key: bool }
#[derive(Clone, PartialEq, Debug)]
pub struct Track { pub entry: Vec<u8>, pub timescale: u32, pub w: u16, pub h: u16, pub media_start: i64 }

fn bx(t: &[u8; 4], parts: &[&[u8]]) -> Vec<u8> {
    let n = 8 + parts.iter().map(|p| p.len()).sum::<usize>(); let mut o = Vec::with_capacity(n);
    o.extend((n as u32).to_be_bytes()); o.extend(t); for p in parts { o.extend(*p) } o
}
fn be(v: &[u32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_be_bytes()).collect() }

/// `avc1` sample entry for an SPS/PPS pair.
pub fn avc1(w: u16, h: u16, sar: (u32, u32), sps: &[u8], pps: &[u8]) -> Vec<u8> {
    let mut c = vec![1, sps[1], sps[2], sps[3], 0xff, 0xe1]; c.extend((sps.len() as u16).to_be_bytes()); c.extend(sps); c.push(1); c.extend((pps.len() as u16).to_be_bytes()); c.extend(pps);
    let mut e = vec![0u8; 78]; e[7] = 1; e[24..26].copy_from_slice(&w.to_be_bytes()); e[26..28].copy_from_slice(&h.to_be_bytes());
    e[29] = 0x48; e[33] = 0x48; e[41] = 1; e[75] = 24; e[76] = 0xff; e[77] = 0xff;
    bx(b"avc1", &[&e, &bx(b"avcC", &[&c]), &bx(b"pasp", &[&be(&[sar.0, sar.1])])])
}

pub struct Writer { f: BufWriter<File>, path: String, track: Track, samples: Vec<Sample>, len: u64, faststart: bool }
const HEAD: u64 = 32 + 16;
impl Writer {
    pub fn create(path: &str, track: Track, faststart: bool) -> io::Result<Self> {
        let mut f = BufWriter::with_capacity(1 << 20, File::options().read(true).write(true).create(true).truncate(true).open(path)?);
        f.write_all(&Self::ftyp())?; f.write_all(&[0; 16])?;
        Ok(Writer { f, path: path.into(), track, samples: vec![], len: 0, faststart })
    }
    fn ftyp() -> Vec<u8> { bx(b"ftyp", &[b"isom", &be(&[0x200]), b"isomiso2avc1mp41"]) }
    pub fn push(&mut self, d: &[u8], dur: u32, cts: i32, key: bool) -> io::Result<()> {
        self.f.write_all(d)?; self.len += d.len() as u64; self.samples.push(Sample { size: d.len() as u32, dur, cts, key }); Ok(())
    }
    fn mdat(&self) -> Vec<u8> { let mut m = be(&[1]); m.extend(b"mdat"); m.extend((self.len + 16).to_be_bytes()); m }
    fn moov(&self, base: u64) -> Vec<u8> {
        let (t, s) = (&self.track, &self.samples); let ts = t.timescale as u64; let dur: u64 = s.iter().map(|x| x.dur as u64).sum(); let ms = (dur * 1000).div_ceil(ts) as u32;
        let mx = be(&[0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000]);
        let mvhd = bx(b"mvhd", &[&be(&[0, 0, 0, 1000, ms, 0x10000, 0x01000000, 0, 0]), &mx, &[0; 24], &be(&[2])]);
        let tkhd = bx(b"tkhd", &[&be(&[3, 0, 0, 1, 0, ms, 0, 0, 0, 0]), &mx, &be(&[(t.w as u32) << 16, (t.h as u32) << 16])]);
        let edts = bx(b"edts", &[&bx(b"elst", &[&be(&[0, 1, ms, t.media_start as u32, 0x10000])])]);
        let mut md = be(&[1 << 24, 0, 0, 0, 0, t.timescale]); md.extend(dur.to_be_bytes()); md.extend([0x55, 0xc4, 0, 0]);
        let hdlr = bx(b"hdlr", &[&be(&[0, 0]), b"vide", &[0; 12], b"VideoHandler\0"]);
        fn runs<T: PartialEq + Copy>(v: impl Iterator<Item = T>, f: impl Fn(T) -> u32) -> Vec<u8> {
            let mut r: Vec<(u32, T)> = vec![]; for x in v { match r.last_mut() { Some(l) if l.1 == x => l.0 += 1, _ => r.push((1, x)) } }
            let mut o = be(&[r.len() as u32]); for (n, x) in r { o.extend(be(&[n, f(x)])) } o
        }
        let stts = bx(b"stts", &[&be(&[0]), &runs(s.iter().map(|x| x.dur), |x| x)]);
        let ctts = if s.iter().any(|x| x.cts != 0) { bx(b"ctts", &[&be(&[if s.iter().any(|x| x.cts < 0) { 1 << 24 } else { 0 }]), &runs(s.iter().map(|x| x.cts), |x| x as u32)]) } else { vec![] };
        let keys: Vec<u32> = s.iter().enumerate().filter(|x| x.1.key).map(|x| x.0 as u32 + 1).collect();
        let stss = if keys.len() == s.len() { vec![] } else { bx(b"stss", &[&be(&[0, keys.len() as u32]), &be(&keys)]) };
        const PER: usize = 15; let full = (s.len() / PER) as u32; let rem = (s.len() % PER) as u32; let mut e = vec![];
        if full > 0 { e.extend([1, PER as u32, 1]) } if rem > 0 { e.extend([full + 1, rem, 1]) }
        let stsc = bx(b"stsc", &[&be(&[0, e.len() as u32 / 3]), &be(&e)]);
        let stsz = bx(b"stsz", &[&be(&[0, 0, s.len() as u32]), &be(&s.iter().map(|x| x.size).collect::<Vec<_>>())]);
        let mut o = base; let off: Vec<u64> = s.chunks(PER).map(|c| { let a = o; o += c.iter().map(|x| x.size as u64).sum::<u64>(); a }).collect();
        let co = if self.len + (1 << 26) > u32::MAX as u64 { bx(b"co64", &[&be(&[0, off.len() as u32]), &off.iter().flat_map(|x| x.to_be_bytes()).collect::<Vec<_>>()]) }
                 else { bx(b"stco", &[&be(&[0, off.len() as u32]), &be(&off.iter().map(|&x| x as u32).collect::<Vec<_>>())]) };
        let stbl = bx(b"stbl", &[&bx(b"stsd", &[&be(&[0, 1]), &t.entry]), &stts, &ctts, &stss, &stsc, &stsz, &co]);
        let dinf = bx(b"dinf", &[&bx(b"dref", &[&be(&[0, 1]), &bx(b"url ", &[&be(&[1])])])]);
        let minf = bx(b"minf", &[&bx(b"vmhd", &[&be(&[1, 0, 0])]), &dinf, &stbl]);
        bx(b"moov", &[&mvhd, &bx(b"trak", &[&tkhd, &edts, &bx(b"mdia", &[&bx(b"mdhd", &[&md]), &hdlr, &minf])])])
    }
    pub fn finish(mut self) -> io::Result<(usize, u64)> {
        let m = self.mdat(); let n = self.samples.len();
        if !self.faststart {
            let moov = self.moov(HEAD); self.f.write_all(&moov)?; self.f.seek(SeekFrom::Start(32))?; self.f.write_all(&m)?; self.f.flush()?;
            return Ok((n, HEAD + self.len + moov.len() as u64));
        }
        self.f.flush()?;
        let moov = self.moov(HEAD + self.moov(0).len() as u64); let tmp = format!("{}.faststart.tmp", self.path); let mut f = self.f.into_inner().map_err(|e| e.into_error())?;
        let r = (|| { let mut o = BufWriter::with_capacity(1 << 20, File::create(&tmp)?); o.write_all(&Self::ftyp())?; o.write_all(&moov)?; o.write_all(&m)?;
            f.seek(SeekFrom::Start(HEAD))?; io::copy(&mut f, &mut o)?; o.flush() })();
        drop(f); // Windows does not replace a file that is still open
        if let Err(e) = r.and_then(|_| std::fs::rename(&tmp, &self.path)) { let _ = std::fs::remove_file(&tmp); return Err(e) }
        Ok((n, HEAD + self.len + moov.len() as u64))
    }
}

/// A single-video-track MP4 opened for stream copy.
pub struct Reader { pub track: Track, pub samples: Vec<Sample>, offs: Vec<u64>, f: File }
fn kids(d: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let (mut p, mut o) = (0, vec![]);
    while p + 8 <= d.len() { let n = u32at(d, p) as usize; if n < 8 || p + n > d.len() { break } o.push((d[p + 4..p + 8].try_into().unwrap(), &d[p + 8..p + n])); p += n } o
}
fn u32at(d: &[u8], p: usize) -> u32 { d.get(p..p + 4).map_or(0, |b| u32::from_be_bytes(b.try_into().unwrap())) }
fn find<'a>(d: &'a [u8], path: &[&[u8; 4]]) -> Option<&'a [u8]> { let mut d = d; for t in path { d = kids(d).into_iter().find(|k| k.0 == **t)?.1 } Some(d) }
fn read_some(f: &mut File, b: &mut [u8]) -> io::Result<usize> { let mut n = 0; while n < b.len() { match f.read(&mut b[n..])? { 0 => break, k => n += k } } Ok(n) }
/// A sample entry without `btrt`: that box only holds bitrate statistics, which differ between segments.
fn without_btrt(e: &[u8]) -> Vec<u8> {
    let mut o = e[..86].to_vec(); for (t, b) in kids(&e[86..]) { if &t != b"btrt" { o.extend(bx(&t, &[b])) } }
    let n = (o.len() as u32).to_be_bytes(); o[..4].copy_from_slice(&n); o
}
impl Reader {
    /// Err(reason) means the file is outside what the native copy path handles.
    pub fn open(path: &str) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("{path}: {e}"))?; let end = f.metadata().map_err(|e| e.to_string())?.len(); let mut p = 0; let mut moov = None;
        while p + 8 <= end {
            let mut h = [0; 16]; f.seek(SeekFrom::Start(p)).map_err(|e| e.to_string())?; let got = read_some(&mut f, &mut h).map_err(|e| e.to_string())?; if got < 8 { break }
            let (mut n, mut hd) = (u32at(&h, 0) as u64, 8); if n == 1 { n = u64::from_be_bytes(h[8..].try_into().unwrap()); hd = 16 } if n == 0 { n = end - p } if n < hd || n > end - p { return Err(format!("{path}: not a readable MP4")) }
            if &h[4..8] == b"moov" { let mut b = vec![0; (n - hd) as usize]; f.seek(SeekFrom::Start(p + hd)).and_then(|_| f.read_exact(&mut b)).map_err(|e| e.to_string())?; moov = Some(b) }
            p += n;
        }
        let moov = moov.ok_or(format!("{path}: no MP4 index"))?; let traks: Vec<_> = kids(&moov).into_iter().filter(|k| &k.0 == b"trak").collect();
        if traks.len() != 1 || kids(&moov).iter().any(|k| &k.0 == b"mvex") { return Err(format!("{path}: not a plain single-track MP4")) }
        let t = traks[0].1; let bad = || format!("{path}: incomplete MP4 index");
        if find(t, &[b"mdia", b"hdlr"]).ok_or_else(bad)?.get(8..12) != Some(b"vide") { return Err(format!("{path}: not a video track")) }
        let mdhd = find(t, &[b"mdia", b"mdhd"]).ok_or_else(bad)?; let timescale = u32at(mdhd, if mdhd.first() == Some(&1) { 20 } else { 12 });
        let tk = find(t, &[b"tkhd"]).ok_or_else(bad)?; let at = if tk.first() == Some(&1) { 52 } else { 40 };
        if (0..9).any(|i| u32at(tk, at + 4 * i) != [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000][i]) { return Err(format!("{path}: rotated video")) }
        let st = find(t, &[b"mdia", b"minf", b"stbl"]).ok_or_else(bad)?; let g = |n: &[u8; 4]| find(st, &[n]);
        let stsd = g(b"stsd").ok_or_else(bad)?; if u32at(stsd, 4) != 1 || stsd.len() < 94 || u32at(stsd, 8) as usize != stsd.len() - 8 { return Err(format!("{path}: several sample formats")) }
        let entry = without_btrt(&stsd[8..]); let (w, h) = (u16::from_be_bytes([entry[32], entry[33]]), u16::from_be_bytes([entry[34], entry[35]]));
        let media_start = match find(t, &[b"edts", b"elst"]) { None => 0, Some(e) if e.first() == Some(&0) && u32at(e, 4) == 1 && (u32at(e, 12) as i32) >= 0 && u32at(e, 16) == 0x10000 => u32at(e, 12) as i32 as i64, _ => return Err(format!("{path}: complex edit list")) };
        let sz = g(b"stsz").ok_or_else(bad)?; let n = u32at(sz, 8) as usize; if sz.len() < 12 || (u32at(sz, 4) == 0 && n > (sz.len() - 12) / 4) || n as u64 * u32at(sz, 4) as u64 > end { return Err(bad()) }
        let mut s: Vec<Sample> = (0..n).map(|i| Sample { size: if u32at(sz, 4) > 0 { u32at(sz, 4) } else { u32at(sz, 12 + 4 * i) }, dur: 0, cts: 0, key: false }).collect();
        let ex = |b: &[u8]| -> Vec<u32> { (0..(u32at(b, 4) as usize).min(b.len() / 8)).flat_map(|i| std::iter::repeat_n(u32at(b, 12 + 8 * i), u32at(b, 8 + 8 * i) as usize)).take(n).collect() };
        let durs = ex(g(b"stts").ok_or_else(bad)?); if durs.len() != n || n == 0 { return Err(bad()) } for (s, d) in s.iter_mut().zip(durs) { s.dur = d } if let Some(c) = g(b"ctts") { for (s, d) in s.iter_mut().zip(ex(c)) { s.cts = d as i32 } }
        match g(b"stss") { None => for x in &mut s { x.key = true }, Some(b) => for i in 0..(u32at(b, 4) as usize).min(b.len() / 4) { if let Some(x) = (u32at(b, 8 + 4 * i) as usize).checked_sub(1).and_then(|k| s.get_mut(k)) { x.key = true } } }
        let chunks: Vec<u64> = if let Some(b) = g(b"stco") { (0..(u32at(b, 4) as usize).min(b.len() / 4)).map(|i| u32at(b, 8 + 4 * i) as u64).collect() } else { let b = g(b"co64").ok_or_else(bad)?; (0..(u32at(b, 4) as usize).min(b.len() / 8)).map(|i| (u32at(b, 8 + 8 * i) as u64) << 32 | u32at(b, 12 + 8 * i) as u64).collect() };
        let sc = g(b"stsc").ok_or_else(bad)?; let m = (u32at(sc, 4) as usize).min(sc.len() / 12); let (mut offs, mut k) = (Vec::with_capacity(n), 0);
        for (i, &c) in chunks.iter().enumerate() {
            while k + 1 < m && u32at(sc, 8 + 12 * (k + 1)) as usize <= i + 1 { k += 1 }
            let mut o = c; for _ in 0..u32at(sc, 12 + 12 * k) { if offs.len() == n { break } offs.push(o); o = o.saturating_add(s[offs.len() - 1].size as u64) }
        }
        if offs.len() != n || timescale == 0 || offs.iter().zip(&s).any(|(&o, s)| o.saturating_add(s.size as u64) > end) { return Err(bad()) }
        Ok(Reader { track: Track { entry, timescale, w, h, media_start }, samples: s, offs, f })
    }
    pub fn read(&mut self, i: usize, b: &mut Vec<u8>) -> io::Result<()> { b.resize(self.samples[i].size as usize, 0); self.f.seek(SeekFrom::Start(self.offs[i]))?; self.f.read_exact(b) }
}
