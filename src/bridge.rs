//! Any input, any filter, sound included: the real ffmpeg reads and filters, rempeg encodes the picture.
//! ffmpeg sends one Matroska stream with raw frames plus finished sound and subtitles. The frames go to the encoder, the rest to
//! a side file that is joined with the new picture at the end without being encoded again.
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

/// How to run a job through the bridge.
#[derive(Debug, PartialEq)]
pub struct Plan { pub read: Vec<String>, pub join: Vec<String>, pub simple: bool, pub crf: f32, pub gop: u32, pub threads: usize, pub fast: bool, pub overwrite: bool, pub quiet: bool, pub stdin: bool, pub out: String }

const FLAGS: [&str; 21] = ["-an", "-sn", "-dn", "-shortest", "-hide_banner", "-nostdin", "-nostats", "-stats", "-copyts", "-start_at_zero", "-ignore_unknown", "-copyinkf", "-bitexact", "-re", "-autorotate", "-noautorotate", "-noaccurate_seek", "-accurate_seek", "-find_stream_info", "-isync", "-xerror"];
pub fn preset(v: &str) -> Option<bool> { match v { "ultrafast" | "superfast" | "veryfast" | "faster" | "fast" => Some(true), "medium" | "slow" | "slower" | "veryslow" | "placebo" => Some(false), _ => None } }

/// Turn an ffmpeg command line for one H.264 file into a bridge job, or say why the real encoder is needed.
pub fn plan(args: &[String]) -> Result<Plan, String> {
    let mut p = Plan { read: vec![], join: vec![], simple: true, crf: 23., gop: 250, threads: 0, fast: false, overwrite: false, quiet: false, stdin: false, out: String::new() };
    let (mut codec, mut sound, mut subs, mut mapped, mut fmt, mut late) = (None, false, false, false, None::<String>, false); let last = args.iter().rposition(|a| a == "-i").ok_or("no input")?; let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str(); let after = i > last + 1; i += 1;
        match a { "-y" => { p.overwrite = true; continue } "-n" => { p.overwrite = false; continue } "-hide_banner" | "-nostdin" | "-nostats" | "-stats" => continue, "-vn" => return Err("no picture".into()), _ => {} }
        if !a.starts_with('-') || a == "-" { if !after || !p.out.is_empty() { return Err("several outputs".into()) } p.out = a.into(); continue }
        if late { return Err(format!("option {a} after the output")) } if !p.out.is_empty() { late = true; i -= 1; continue }
        if FLAGS.contains(&a) { p.read.push(a.into()); if a == "-sn" { subs = true } continue }
        let v = args.get(i).ok_or(format!("option {a}"))?.clone(); i += 1; let bad = || format!("{a} {v}");
        if matches!(a, "-v" | "-loglevel") { p.quiet = matches!(v.as_str(), "quiet" | "error" | "fatal" | "panic" | "warning"); continue }
        if a == "-i" && matches!(v.as_str(), "-" | "pipe:" | "pipe:0" | "/dev/stdin") { p.stdin = true }
        if !after { p.read.extend([a.into(), v]); continue }
        match a {
            "-c:v" | "-vcodec" | "-codec:v" | "-c:v:0" => { if !matches!(v.as_str(), "libx264" | "h264") { return Err(format!("encoder {v}")) } codec = Some(()) }
            "-crf" => p.crf = v.parse().ok().filter(|c| (0.0..=51.).contains(c)).ok_or_else(bad)?, "-g" => p.gop = v.parse().ok().filter(|&g| g > 0).ok_or_else(bad)?,
            "-threads" => p.threads = v.parse().map_err(|_| bad())?, "-preset" => p.fast = preset(&v).ok_or_else(bad)?, "-pix_fmt" if v == "yuv420p" => {}
            "-tune" if matches!(v.as_str(), "film" | "animation" | "grain" | "stillimage" | "psnr" | "ssim" | "fastdecode") => {} "-profile:v" if v == "high" => {}
            "-movflags" => { p.simple &= matches!(v.as_str(), "+faststart" | "faststart"); p.join.extend([a.into(), v]) }
            "-f" => { p.join.extend([a.into(), v.clone()]); fmt = Some(v) }
            "-fps_mode" | "-vsync" if matches!(v.as_str(), "cfr" | "1" | "auto" | "-1") => {}
            "-metadata" => { p.simple = false; p.join.extend([a.into(), v]) }
            "-c:a" | "-acodec" | "-codec:a" => { sound = true; p.read.extend([a.into(), v]) }
            "-c:s" | "-scodec" | "-codec:s" => { subs = true; if v == "mov_text" { p.read.extend([a.into(), "subrip".into()]); p.join.extend(["-c:s".into(), v]) } else { p.read.extend([a.into(), v]) } }
            "-map" => { mapped = true; p.read.extend([a.into(), v]) }
            "-c" | "-codec" | "-pix_fmt" | "-vframes:v" | "-level" | "-level:v" | "-profile:v" | "-tune" | "-qp" | "-q:v" | "-qscale:v" | "-bf" | "-refs" | "-pass" | "-passlogfile" | "-maxrate" | "-bufsize" | "-minrate" | "-keyint_min" | "-sc_threshold" | "-force_key_frames" | "-flags" | "-coder" | "-fps_mode" | "-vsync" | "-enc_time_base" | "-video_track_timescale" | "-tag:v" | "-vtag" | "-b" | "-b:v" | "-progress" | "-target" => return Err(bad()),
            _ if a.starts_with("-x264") || a.starts_with("-bsf") || a.starts_with("-c:v") || a.starts_with("-b:v") || a.starts_with("-crf") => return Err(bad()),
            _ => p.read.extend([a.into(), v]),
        }
    }
    let ext = p.out.rsplit('.').next().unwrap_or("").to_ascii_lowercase(); if p.out.is_empty() || p.out == "-" || p.out.contains("://") || p.out.starts_with("pipe:") || p.out.contains('%') { return Err(format!("output {}", p.out)) }
    let kind = match fmt.as_deref().unwrap_or(&ext) { "mp4" | "m4v" | "mov" => 0, "mkv" | "matroska" => 1, "ts" | "m2ts" | "mpegts" | "flv" => 2, k => return Err(format!("output type {k}")) };
    if codec.is_none() && kind == 2 { return Err("no video encoder named".into()) } p.simple &= kind == 0;
    if !sound { p.read.extend(["-c:a".into(), "aac".into()]) } if kind != 1 && !subs { if mapped { p.read.extend(["-c:s".into(), "subrip".into()]); if kind == 0 { p.join.extend(["-c:s".into(), "mov_text".into()]) } } else { p.read.push("-sn".into()) } }
    Ok(p)
}

/// What the stream says about its picture.
#[derive(Clone, Copy, Debug)]
pub struct Picture { pub w: usize, pub h: usize, pub fps: (u32, u32), pub sar: (u32, u32), pub color: [u8; 3], pub full: bool }

struct Src(BufReader<Box<dyn Read + Send>>);
impl Src {
    fn byte(&mut self) -> std::io::Result<Option<u8>> { let mut b = [0]; Ok(if self.0.read(&mut b)? == 0 { None } else { Some(b[0]) }) }
    /// Element id and size. None at the end; size None when the writer left it open.
    fn head(&mut self) -> Result<Option<(u32, Option<u64>)>, String> {
        let e = |_| "the stream from ffmpeg ended early".to_string(); let Some(b) = self.byte().map_err(|e| e.to_string())? else { return Ok(None) };
        let n = b.leading_zeros() as usize; if n > 3 { return Err("bad data in the stream from ffmpeg".into()) } let mut id = b as u32; let mut r = [0; 8]; self.0.read_exact(&mut r[..n]).map_err(e)?; for v in &r[..n] { id = id << 8 | *v as u32 }
        let mut r = [0; 8]; self.0.read_exact(&mut r[..1]).map_err(e)?; let n = r[0].leading_zeros() as usize; if n > 7 { return Err("bad data in the stream from ffmpeg".into()) }
        self.0.read_exact(&mut r[1..=n]).map_err(e)?; let (v, open) = vint(&r[..=n]); Ok(Some((id, (!open).then_some(v))))
    }
    fn body(&mut self, n: u64) -> Result<Vec<u8>, String> { if n > 1 << 31 { return Err("bad size in the stream from ffmpeg".into()) } let mut v = vec![]; (&mut self.0).take(n).read_to_end(&mut v).map_err(|e| e.to_string())?; if v.len() as u64 != n { return Err("the stream from ffmpeg ended early".into()) } Ok(v) }
}
/// Value of a variable-length number that fills `b`, and whether it is the "unknown" marker.
fn vint(b: &[u8]) -> (u64, bool) { let n = b.len(); let mut v = b[0] as u64 & ((1u64 << (8 - n)) - 1); for x in &b[1..] { v = v << 8 | *x as u64 } (v, v == (1u64 << (7 * n)) - 1) }
fn number(b: &[u8]) -> u64 { b.iter().take(8).fold(0, |a, &x| a << 8 | x as u64) }
/// Child elements of a complete element.
fn each<'a>(mut b: &'a [u8], f: &mut dyn FnMut(u32, &'a [u8])) {
    while b.len() > 1 { let n = b[0].leading_zeros() as usize + 1; if n > 4 || b.len() <= n { return } let id = number(&b[..n]) as u32; let k = b[n].leading_zeros() as usize + 1; if k > 8 || b.len() < n + k { return }
        let (s, _) = vint(&b[n..n + k]); let Some(d) = b.get(n + k..).and_then(|r| r.get(..s as usize)) else { return }; f(id, d); b = &b[n + k + s as usize..] }
}
fn element(id: u32, d: &[u8]) -> Vec<u8> { let mut o: Vec<u8> = id.to_be_bytes().into_iter().skip_while(|b| *b == 0).collect(); o.extend((1u64 << 56 | d.len() as u64).to_be_bytes()); o.extend(d); o }
/// Frame duration in nanoseconds to an exact rate.
pub fn rate(ns: u64) -> Option<(u32, u32)> {
    let best = |d: u64| { let n = (1_000_000_000 * d + ns / 2) / ns; (n > 0 && (1_000_000_000 * d).abs_diff(n * ns) <= n).then_some((n as u32, d as u32)) };
    if ns == 0 { return None } [1, 1001].into_iter().chain(2..1001).find_map(best)
}

pub struct Demux { s: Src, video: u64, rest: Option<BufWriter<File>>, open: bool, pub pic: Picture, /// Time of the first frame in milliseconds.
    pub start: Option<i64>, time: i64, frame: usize, held: Vec<u8> }
impl Demux {
    /// Read up to the track list. `side` is where everything but the picture goes, if there is anything.
    pub fn open(r: Box<dyn Read + Send>, side: &Path) -> Result<Demux, String> {
        let mut s = Src(BufReader::with_capacity(1 << 20, r)); let mut top = vec![]; let io = |e: std::io::Error| format!("{}: {e}", side.display());
        loop {
            let Some((id, n)) = s.head()? else { return Err("ffmpeg delivered nothing".into()) };
            if id == 0x18538067 { continue } let b = s.body(n.ok_or("bad data in the stream from ffmpeg")?)?;
            if id != 0x1654AE6B { if !matches!(id, 0x114D9B74 | 0xEC | 0xBF) { if id == 0x1A45DFA3 { top.extend(element(id, &b)); top.extend([0x18, 0x53, 0x80, 0x67, 1, 255, 255, 255, 255, 255, 255, 255]) } else { top.extend(element(id, &b)) } } continue }
            let (mut keep, mut others, mut video) = (vec![], 0, None);
            each(&b, &mut |id, t| { if id != 0xAE { return }
                let (mut num, mut kind, mut raw, mut ns) = (0, 0, false, 0); let mut p = Picture { w: 0, h: 0, fps: (0, 0), sar: (1, 1), color: [2; 3], full: false }; let mut disp = (0, 0);
                each(t, &mut |id, v| match id { 0xD7 => num = number(v), 0x83 => kind = number(v), 0x86 => raw = v.starts_with(b"V_UNCOMPRESSED"), 0x23E383 => ns = number(v),
                    0xE0 => each(v, &mut |id, v| match id { 0xB0 => p.w = number(v) as usize, 0xBA => p.h = number(v) as usize, 0x54B0 => disp.0 = number(v), 0x54BA => disp.1 = number(v),
                        0x55B0 => each(v, &mut |id, v| match id { 0x55B1 => p.color[2] = number(v) as u8, 0x55B9 => p.full = number(v) == 2, 0x55BA => p.color[1] = number(v) as u8, 0x55BB => p.color[0] = number(v) as u8, _ => {} }), _ => {} }), _ => {} });
                if kind == 1 && raw && video.is_none() { p.fps = rate(ns).unwrap_or((0, 0)); if disp.0 > 0 && disp.1 > 0 && p.w > 0 && p.h > 0 { p.sar = ratio(disp.0 * p.h as u64, disp.1 * p.w as u64) } video = Some((num, p)) } else { others += 1; keep.extend(element(0xAE, t)) } });
            let (video, pic) = video.ok_or("no picture")?; if pic.w > 16384 || pic.h > 16384 || pic.w * pic.h == 0 { return Err(format!("frame size {}x{}", pic.w, pic.h)) } let mut rest = None;
            if others > 0 { let mut f = BufWriter::new(File::create(side).map_err(io)?); top.extend(element(0x1654AE6B, &keep)); f.write_all(&top).map_err(io)?; rest = Some(f) }
            return Ok(Demux { s, video, rest, open: false, frame: pic.w.div_ceil(2) * pic.h.div_ceil(2) * 2 + pic.w * pic.h, pic, start: None, time: 0, held: vec![] });
        }
    }
    pub fn has_rest(&self) -> bool { self.rest.is_some() }
    pub fn next(&mut self) -> Result<Option<Vec<u8>>, String> {
        loop {
            let Some((id, n)) = self.s.head()? else { self.group(&[])?; if let Some(f) = &mut self.rest { f.flush().map_err(|e| e.to_string())? } return Ok(None) };
            if id != 0x9B { self.group(&[])? } if id == 0x1F43B675 { self.open = false; continue } if id == 0xA0 { continue }
            let n = n.ok_or("bad data in the stream from ffmpeg")?;
            if matches!(id, 0xA3 | 0xA1) { // block: track number, 16-bit time, flags, data
                let mut h = [0; 11]; self.s.0.read_exact(&mut h[..1]).map_err(|e| e.to_string())?; let k = h[0].leading_zeros() as usize + 1; if k > 8 || n < k as u64 + 3 { return Err("bad block in the stream from ffmpeg".into()) }
                self.s.0.read_exact(&mut h[1..k + 3]).map_err(|_| "the stream from ffmpeg ended early")?; let d = self.s.body(n - k as u64 - 3)?;
                if vint(&h[..k]).0 == self.video { if d.len() != self.frame { return Err("a frame from ffmpeg has the wrong size".into()) } if self.start.is_none() { self.start = Some(self.time + i16::from_be_bytes([h[k], h[k + 1]]) as i64) } return Ok(Some(d)) }
                if self.rest.is_some() { if !self.open { self.open = true; let t = element(0xE7, &(self.time as u64).to_be_bytes()); self.put(&[0x1F, 0x43, 0xB6, 0x75, 1, 255, 255, 255, 255, 255, 255, 255])?; self.put(&t)? }
                    let mut b = h[..k + 3].to_vec(); b.extend(d); if id == 0xA1 { self.held = b } else { self.put(&element(id, &b))? } }
                continue;
            }
            let b = self.s.body(n)?; if id == 0xE7 { self.time = number(&b) as i64 }
            // A grouped block (subtitles) waits for the duration that follows it; tags and chapters are kept as they are.
            if id == 0x9B { self.group(&b)? } else if matches!(id, 0x1254C367 | 0x1043A770) { self.put(&element(id, &b))? }
        }
    }
    fn put(&mut self, b: &[u8]) -> Result<(), String> { if let Some(f) = &mut self.rest { f.write_all(b).map_err(|e| e.to_string())? } Ok(()) }
    fn group(&mut self, dur: &[u8]) -> Result<(), String> { if self.held.is_empty() { return Ok(()) } let mut g = element(0xA1, &std::mem::take(&mut self.held)); if !dur.is_empty() { g.extend(element(0x9B, dur)) } self.put(&element(0xA0, &g)) }
}
/// Pixel shape from rounded display sizes: the simplest fraction within 0.2%.
fn ratio(a: u64, b: u64) -> (u32, u32) { let r = a as f64 / b as f64; (1..=255u32).map(|d| ((r * d as f64).round() as u32, d)).find(|&(n, d)| n > 0 && n < 65536 && (n as f64 / d as f64 / r - 1.).abs() < 0.002).unwrap_or((1, 1)) }

fn command(exe: &Path) -> Command { let mut c = Command::new(exe); c.env("REMPEG_CHILD", "1"); c }
/// Start the reading ffmpeg.
pub fn start(exe: &Path, p: &Plan) -> Result<Child, String> {
    let mut c = command(exe); c.args(["-hide_banner", "-v", "error"]); if !p.stdin { c.arg("-nostdin"); c.stdin(Stdio::null()); }
    c.args(&p.read).args(["-c:v", "rawvideo", "-pix_fmt", "yuv420p", "-fps_mode", "cfr", "-f", "matroska", "pipe:1"]).stdout(Stdio::piped()); c.spawn().map_err(|e| format!("{}: {e}", exe.display()))
}
/// Join the encoded picture with the side file.
pub fn join(exe: &Path, p: &Plan, video: &Path, side: Option<&Path>, start_ms: i64) -> Result<(), String> {
    let mut c = command(exe); c.args(["-hide_banner", "-v", "error", "-nostdin", "-y", "-copyts", "-i"]).arg(video); // -copyts: ffmpeg would move each file to start at zero
    // The stream starts at zero, so sound that leads the picture (an encoder's run-in, or a cut inside a sound frame) has pushed the
    // picture back. Moving the sound forward again lets the output file mark that part as not to be played.
    if let Some(s) = side { if start_ms != 0 { c.args(["-itsoffset", &format!("{:.3}", -start_ms as f64 / 1000.)]); } c.arg("-i").arg(s).args(["-map", "0", "-map", "1", "-map_metadata", "1", "-map_chapters", "1"]); }
    c.args(["-c", "copy"]).args(&p.join); let s = c.arg(file(&p.out)).status().map_err(|e| format!("{}: {e}", exe.display()))?; if s.success() { Ok(()) } else { Err("ffmpeg could not join picture and sound".into()) }
}
fn file(p: &str) -> String { if p.starts_with('-') { format!("./{p}") } else { p.into() } }
/// Working files beside the output, removed when dropped.
pub struct Temp(pub PathBuf, pub PathBuf);
impl Temp { pub fn new(out: &str) -> Temp { let n = |s: &str| PathBuf::from(format!("{out}.{}.{s}", std::process::id())); let t = Temp(n("picture.mp4"), n("rest.mkv")); #[cfg(unix)] interrupt::watch(&t); t } pub fn clear(&self) { let _ = std::fs::remove_file(&self.0); let _ = std::fs::remove_file(&self.1); } }

/// Ctrl-C and `kill` also remove the working files.
#[cfg(unix)]
mod interrupt {
    use std::os::unix::ffi::OsStrExt;
    use std::sync::OnceLock;
    extern "C" { fn signal(n: i32, f: usize) -> usize; fn unlink(p: *const std::ffi::c_char) -> i32; fn _exit(c: i32) -> !; }
    static FILES: OnceLock<[std::ffi::CString; 2]> = OnceLock::new();
    extern "C" fn quit(n: i32) { if let Some(f) = FILES.get() { for p in f { unsafe { unlink(p.as_ptr()); } } } unsafe { _exit(128 + n) } }
    pub fn watch(t: &super::Temp) {
        let c = |p: &std::path::Path| std::ffi::CString::new(p.as_os_str().as_bytes()).unwrap_or_default();
        // SAFETY: the handler only calls `unlink` and `_exit`, which are allowed in a signal handler, on strings that are never freed. 1 HUP, 2 INT, 15 TERM.
        if FILES.set([c(&t.0), c(&t.1)]).is_ok() { for n in [1, 2, 15] { unsafe { signal(n, quit as *const () as usize); } } }
    }
}
