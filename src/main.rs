//! rempeg: an ffmpeg-style command that turns frames into H.264 MP4 quickly.
//! Jobs outside the native path are handed, unchanged, to the real ffmpeg.
mod bridge; mod json; mod mcp; mod cabac; mod dsp; mod h264; mod jpeg; mod look; mod mp4; mod tables;
#[cfg(test)] mod tests;
use h264::{Config, Encoder, Yuv};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Pix { Yuv420, Rgb(usize, [usize; 3]) }
#[derive(Clone, PartialEq, Debug)]
enum Input { JpegPipe(String), JpegSeq(String, u32), Raw(String, Pix, usize, usize), Concat(String), Copy(String) }
#[derive(Clone, PartialEq, Debug)]
struct Job { input: Input, fps: (u32, u32), crf: f32, gop: u32, threads: usize, fast: bool, faststart: bool, overwrite: bool, quiet: bool, out: String }

const VERSION: &str = env!("CARGO_PKG_VERSION");
const HELP: &str = "rempeg - fast H.264 encoder with ffmpeg-style options

Use it like ffmpeg:
  rempeg -i anything.mov -vf scale=1280:-2 -c:v libx264 -crf 20 -c:a aac out.mp4
  rempeg -framerate 30 -i frames/%04d.png -i music.wav -c:v libx264 -crf 17 -shortest out.mp4

Needs nothing else installed:
  JPEG pipe      ... | rempeg -f image2pipe -framerate 30 -c:v mjpeg -i - -c:v libx264 -crf 17 -pix_fmt yuv420p out.mp4
  JPEG sequence  rempeg -framerate 30 -i frames/%04d.jpg -c:v libx264 -crf 17 -pix_fmt yuv420p out.mp4
  raw frames     ... | rempeg -f rawvideo -pix_fmt rgb24 -s 1920x1080 -r 30 -i - -c:v libx264 -crf 17 -pix_fmt yuv420p out.mp4
  join segments  rempeg -f concat -safe 0 -i list.txt -c copy out.mp4

With ffmpeg installed (on PATH, or named in REMPEG_FFMPEG):
  Any input, filter, sound or subtitle, to mp4, mov, mkv, ts or flv: ffmpeg reads it, rempeg encodes the picture.
  Everything else (other encoders, bitrate targets, 10-bit, 4:4:4) runs in ffmpeg unchanged.

Options: -crf N  -preset P  -g N  -r/-framerate N  -threads N  -movflags +faststart  -y  -n  -v LEVEL
-preset fast and quicker trade some size for speed; all others are the normal mode.
REMPEG_NO_FALLBACK=1 forbids the use of ffmpeg.
rempeg agents   add rempeg to Claude Code, Codex, Gemini CLI, VS Code and others
rempeg mcp      the tool server those agents start (Model Context Protocol)";

fn parse_fps(s: &str) -> Option<(u32, u32)> {
    let ok = |a: u32, b: u32| -> Option<(u32, u32)> { if a == 0 || b == 0 { return None } let (mut x, mut y) = (a, b); while y > 0 { (x, y) = (y, x % y) } let r = (a / x, b / x); (r.0 <= 1_000_000 && r.1 <= 100_000 && r.0 / r.1 <= 1000).then_some(r) };
    if let Some((a, b)) = s.split_once('/') { return ok(a.parse().ok()?, b.parse().ok()?) }
    if let Ok(n) = s.parse::<u32>() { return ok(n, 1) }
    let f: f64 = s.parse().ok()?; if !(f > 0. && f < 1000.) { return None }
    for (n, d) in [(24000, 1001), (30000, 1001), (60000, 1001)] { if (f - n as f64 / d as f64).abs() < 0.005 { return Some((n, d)) } }
    ok((f * 1000.).round() as u32, 1000)
}

fn cores(asked: usize) -> usize { if asked > 0 { asked.min(64) } else { std::thread::available_parallelism().map_or(4, |n| n.get()).min(16) } }

/// Split `dir/%04d.jpg` into prefix, zero-padded width and suffix.
fn pattern(p: &str) -> Option<(&str, usize, &str)> {
    let (a, r) = p.split_once('%')?; let (w, b) = r.split_once('d')?; if b.contains('%') || !w.bytes().all(|c| c.is_ascii_digit()) || w.len() > 2 { return None }
    Some((a, if w.is_empty() { 0 } else { w.parse().ok()? }, b))
}

/// Understand the command line, or say why it needs the real ffmpeg.
fn parse(args: &[String]) -> Result<Job, String> {
    let (mut fmt, mut dec, mut pix, mut size, mut fps, mut input, mut start) = (None, None, None, None, None, None::<String>, 0);
    let (mut codec, mut crf, mut gop, mut threads, mut faststart, mut opix, mut ofps, mut out) = (None, 23f32, 250u32, 0usize, false, None, None, None::<String>);
    let (mut over, mut quiet, mut fast) = (false, false, false); let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "-" || !a.starts_with('-') { if out.is_some() { return Err("several outputs".into()) } out = Some(a.clone()); continue }
        if out.is_some() && !matches!(a.as_str(), "-y" | "-n") { return Err(format!("option {a} after the output")) }
        match a.as_str() { "-y" => { over = true; continue } "-n" => { over = false; continue } "-hide_banner" | "-nostdin" | "-nostats" | "-stats" => continue, "-an" if input.is_some() => continue, _ => {} }
        let v = it.next().ok_or(format!("option {a}"))?.as_str(); let bad = || format!("{a} {v}"); let pre = input.is_none();
        match (a.as_str(), pre) {
            ("-v" | "-loglevel", _) => quiet = matches!(v, "quiet" | "error" | "fatal" | "panic" | "warning"),
            ("-f", true) => fmt = Some(v), ("-c:v" | "-vcodec" | "-codec:v", true) => dec = Some(v), ("-pix_fmt" | "-pixel_format", true) => pix = Some(v),
            ("-s" | "-video_size" | "-s:v", true) => size = Some(v.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))).ok_or_else(bad)?),
            ("-framerate" | "-r", true) => fps = Some(parse_fps(v).ok_or_else(bad)?), ("-start_number", true) => start = v.parse().map_err(|_| bad())?, ("-safe" | "-threads", true) => {}
            ("-i", true) => input = Some(v.into()), ("-i", false) => return Err("several inputs".into()),
            ("-c:v" | "-vcodec" | "-codec:v" | "-c" | "-codec", false) => codec = Some(v), ("-preset", false) => fast = bridge::preset(v).ok_or_else(bad)?,
            ("-crf", false) => crf = v.parse().ok().filter(|c| (0.0..=51.).contains(c)).ok_or_else(bad)?, ("-g", false) => gop = v.parse().ok().filter(|&g| g > 0).ok_or_else(bad)?,
            ("-threads", false) => threads = v.parse().map_err(|_| bad())?, ("-pix_fmt", false) => opix = Some(v), ("-r", false) => ofps = Some(parse_fps(v).ok_or_else(bad)?),
            ("-movflags", false) if matches!(v, "+faststart" | "faststart") => faststart = true, ("-f", false) if v == "mp4" => {}
            _ => return Err(format!("option {a} {v}")),
        }
    }
    let (i, out) = (input.ok_or("no input")?, out.ok_or("no output")?);
    if out == "-" || !matches!(out.rsplit('.').next(), Some("mp4" | "m4v" | "mov")) { return Err(format!("output type of {out}")) }
    let copy = codec == Some("copy");
    if fmt != Some("rawvideo") && (size.is_some() || pix.is_some()) || copy && fps.is_some() { return Err("input options".into()) }
    let input = match (fmt, dec) {
        (Some("concat"), None) if copy => Input::Concat(i),
        (None, None) if copy && i.ends_with(".mp4") => Input::Copy(i),
        _ if copy => return Err("stream copy of this input".into()),
        (Some("image2pipe"), Some("mjpeg")) => Input::JpegPipe(i),
        (None | Some("image2"), None | Some("mjpeg")) if pattern(&i).is_some() && (i.ends_with(".jpg") || i.ends_with(".jpeg")) => Input::JpegSeq(i, start),
        (Some("rawvideo"), None | Some("rawvideo")) => { let (w, h) = size.ok_or("rawvideo without -s")?;
            let p = match pix.unwrap_or("yuv420p") { "yuv420p" => Pix::Yuv420, "rgb24" => Pix::Rgb(3, [0, 1, 2]), "bgr24" => Pix::Rgb(3, [2, 1, 0]), "rgba" | "rgb0" => Pix::Rgb(4, [0, 1, 2]), "bgra" | "bgr0" => Pix::Rgb(4, [2, 1, 0]), p => return Err(format!("pixel format {p}")) };
            if w == 0 || h == 0 || w % 2 + h % 2 > 0 || w > 16384 || h > 16384 { return Err(format!("frame size {w}x{h}")) } Input::Raw(i, p, w, h) }
        _ => return Err(format!("input {i}")),
    };
    if copy { if opix.is_some() || ofps.is_some() { return Err("conversion during stream copy".into()) } }
    else {
        if !matches!(codec, None | Some("libx264" | "h264")) { return Err(format!("encoder {}", codec.unwrap())) }
        if opix != Some("yuv420p") && !(opix.is_none() && matches!(input, Input::Raw(_, Pix::Yuv420, ..))) { return Err("output pixel format other than yuv420p".into()) }
    }
    let fps = fps.unwrap_or((25, 1)); if ofps.is_some_and(|o| o.0 as u64 * fps.1 as u64 != fps.0 as u64 * o.1 as u64) { return Err("frame-rate conversion".into()) }
    Ok(Job { input, fps, crf, gop, threads: cores(threads), fast, faststart, overwrite: over, quiet, out })
}

/// Read one JPEG from a stream of back-to-back JPEGs. None at a clean end.
fn next_jpeg(r: &mut impl BufRead) -> Result<Option<Vec<u8>>, String> {
    let io = |e: std::io::Error| if e.kind() == std::io::ErrorKind::UnexpectedEof { "input ended in the middle of a JPEG".to_string() } else { e.to_string() };
    // Some writers put zero bytes or a newline between images.
    loop { let b = r.fill_buf().map_err(io)?; if b.is_empty() { return Ok(None) } let n = b.iter().take_while(|c| matches!(c, 0 | b'\n' | b'\r')).count(); let more = n == b.len(); r.consume(n); if !more { break } }
    let mut v = vec![0; 2]; r.read_exact(&mut v).map_err(io)?; if v != [0xff, 0xd8] { return Err("input is not a stream of JPEG images".into()) }
    let mut b = [0; 1];
    loop { // header segments, skipped by length so embedded thumbnails do not confuse us
        r.read_exact(&mut b).map_err(io)?; v.push(b[0]); if b[0] != 0xff { return Err("bad JPEG marker".into()) }
        while b[0] == 0xff { r.read_exact(&mut b).map_err(io)?; if b[0] != 0xff { v.push(b[0]) } }
        let mk = b[0]; let mut l = [0; 2]; r.read_exact(&mut l).map_err(io)?; let n = u16::from_be_bytes(l) as usize; if n < 2 { return Err("bad JPEG segment".into()) }
        v.extend(l); let at = v.len(); v.resize(at + n - 2, 0); r.read_exact(&mut v[at..]).map_err(io)?; if mk == 0xda { break }
    }
    loop {
        if r.read_until(0xff, &mut v).map_err(io)? == 0 || v.last() != Some(&0xff) { return Err("input ended in the middle of a JPEG".into()) }
        loop { r.read_exact(&mut b).map_err(io)?; v.push(b[0]); if b[0] != 0xff { break } }
        if b[0] == 0xd9 { return Ok(Some(v)) }
    }
}

fn raw_frame(d: &[u8], p: Pix, w: usize, h: usize) -> Yuv {
    let mut o = Yuv::new(w, h); let (sw, sh) = (o.w, o.h);
    match p {
        Pix::Yuv420 => { for y in 0..h { o.y[y * sw..][..w].copy_from_slice(&d[y * w..][..w]) }
            let (cw, ch) = (w / 2, h / 2); for (k, pl) in [&mut o.u, &mut o.v].into_iter().enumerate() { let s = &d[w * h + k * cw * ch..]; for y in 0..ch { pl[y * sw / 2..][..cw].copy_from_slice(&s[y * cw..][..cw]) } } }
        Pix::Rgb(n, [r, g, b]) => { // BT.601 limited range, chroma from the 2x2 average
            let mut acc = vec![[0i32; 3]; w / 2];
            for y in 0..h { let s = &d[y * w * n..][..w * n]; let ly = &mut o.y[y * sw..][..w];
                for (l, px) in ly.iter_mut().zip(s.chunks_exact(n)) { *l = ((16829 * px[r] as i32 + 33039 * px[g] as i32 + 6416 * px[b] as i32 + (16 << 16) + 32768) >> 16) as u8 }
                if y & 1 == 0 { acc.fill([0; 3]) }
                for (a, px) in acc.iter_mut().zip(s.chunks_exact(2 * n)) { a[0] += px[r] as i32 + px[n + r] as i32; a[1] += px[g] as i32 + px[n + g] as i32; a[2] += px[b] as i32 + px[n + b] as i32 }
                if y & 1 == 1 { let at = y / 2 * sw / 2; for (x, a) in acc.iter().enumerate() {
                    o.u[at + x] = ((-9714 * a[0] - 19070 * a[1] + 28784 * a[2] + (128 << 18) + (1 << 17)) >> 18) as u8;
                    o.v[at + x] = ((28784 * a[0] - 24103 * a[1] - 4681 * a[2] + (128 << 18) + (1 << 17)) >> 18) as u8 } }
            } }
    }
    for (pl, st, rows, w, h) in [(&mut o.y, sw, sh, w, h), (&mut o.u, sw / 2, sh / 2, w / 2, h / 2), (&mut o.v, sw / 2, sh / 2, w / 2, h / 2)] {
        for y in 0..h { let e = pl[y * st + w - 1]; pl[y * st + w..(y + 1) * st].fill(e) } for y in h..rows { pl.copy_within((h - 1) * st..h * st, y * st) }
    }
    o
}

type Frame = Result<(Yuv, usize, usize, look::Low), String>;
/// Helper threads end here instead of returning: a thread that finishes while the main thread is inside
/// `exit(1)` could make the whole program report success (seen with the Windows build).
fn rest() -> ! { loop { std::thread::park() } }

/// Reader thread + decode workers. Frames arrive in order through a queue of one-shot channels.
fn frames(input: Input, workers: usize, demux: Option<Arc<Mutex<bridge::Demux>>>) -> Result<mpsc::Receiver<mpsc::Receiver<Frame>>, String> {
    let open = |p: &str| -> Result<Box<dyn BufRead + Send>, String> { Ok(if p == "-" || p == "pipe:0" || p == "pipe:" { Box::new(BufReader::with_capacity(1 << 20, std::io::stdin())) } else { Box::new(BufReader::with_capacity(1 << 20, std::fs::File::open(p).map_err(|e| format!("{p}: {e}"))?)) }) };
    let mut src: Box<dyn FnMut() -> Result<Option<Vec<u8>>, String> + Send> = match &input {
        _ if demux.is_some() => { let d = demux.unwrap(); Box::new(move || d.lock().unwrap().next()) }
        Input::JpegPipe(p) => { let mut r = open(p)?; Box::new(move || next_jpeg(&mut r)) }
        Input::JpegSeq(p, s) => {
            let (a, width, b) = pattern(p).ok_or("bad image pattern")?; let (a, b, mut n) = (a.to_string(), b.to_string(), *s as u64); let name = move |n: u64| format!("{a}{n:0width$}{b}");
            if let Some(k) = (n..n + 5).find(|&k| std::path::Path::new(&name(k)).exists()) { n = k } else { return Err(format!("{p}: no such images")) }
            Box::new(move || match std::fs::read(name(n)) { Ok(v) => { n += 1; Ok(Some(v)) } Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None), Err(e) => Err(e.to_string()) })
        }
        Input::Raw(p, f, w, h) => { let n = match f { Pix::Yuv420 => w * h * 3 / 2, Pix::Rgb(b, _) => w * h * b }; let mut r = open(p)?;
            Box::new(move || { if r.fill_buf().map_err(|e| e.to_string())?.is_empty() { return Ok(None) } let mut v = vec![0; n]; r.read_exact(&mut v).map_err(|_| "input ended in the middle of a frame")?; Ok(Some(v)) }) }
        _ => unreachable!(),
    };
    let (otx, orx) = mpsc::sync_channel(workers + 2); let (wtx, wrx) = mpsc::channel::<(Vec<u8>, mpsc::Sender<Frame>)>(); let wrx = Arc::new(Mutex::new(wrx));
    for _ in 0..workers { let rx = wrx.clone(); let input = input.clone();
        std::thread::spawn(move || { loop { let j = rx.lock().unwrap().recv(); let Ok((d, tx)) = j else { break };
            let f = match &input { Input::Raw(_, p, w, h) => Ok((raw_frame(&d, *p, *w, *h), *w, *h)), _ => jpeg::decode(&d, false) };
            let _ = tx.send(f.map(|(y, w, h)| { let l = look::Low::new(&y); (y, w, h, l) })); } rest() }); }
    std::thread::spawn(move || { loop {
        let (tx, rx) = mpsc::channel(); if otx.send(rx).is_err() { break }
        match src() { Ok(Some(d)) => { let _ = wtx.send((d, tx)); } Ok(None) => break, Err(e) => { let _ = tx.send(Err(e)); break } }
    } drop((otx, wtx)); rest() });
    Ok(orx)
}

/// Cheap cut detector on every 8th pixel.
fn scene_change(a: &Yuv, b: &Yuv) -> bool {
    let (mut s, mut n) = (0u64, 0u64);
    for y in (4..a.h).step_by(8) { let (p, q) = (&a.y[y * a.w..][..a.w], &b.y[y * a.w..][..a.w]); for x in (4..a.w).step_by(8) { s += p[x].abs_diff(q[x]) as u64; n += 1 } }
    s > 22 * n
}

/// A half-written MP4 has no index and cannot be played, so it is removed when a job fails.
fn cleanup<T>(j: &Job, started: bool, r: Result<T, String>) -> Result<T, String> { if r.is_err() && started { let _ = std::fs::remove_file(&j.out); } r }

fn encode(j: &Job) -> Result<(usize, u64), String> { let mut started = false; let r = encode_to(j, None, &mut started); cleanup(j, started, r) }
fn encode_to(j: &Job, demux: Option<(Arc<Mutex<bridge::Demux>>, bridge::Picture)>, started: &mut bool) -> Result<(usize, u64), String> {
    let rx = frames(j.input.clone(), j.threads.min(4), demux.as_ref().map(|d| d.0.clone()))?; let mut st: Option<(Encoder, mp4::Writer)> = None; let mut last = Instant::now(); let (mut n, mut at) = (0, 0); let mut prev: Option<(Arc<Yuv>, look::Low)> = None;
    let mult = if j.fps.0 < 10000 { 10000u32.div_ceil(j.fps.0) } else { 1 }.next_power_of_two(); // same timescales ffmpeg picks (30 fps -> 15360)
    let dur = j.fps.1 * mult; let mut sent = 0u64; let mut size = (0, 0); let mut open = true; let mut queue: VecDeque<Ahead> = VecDeque::new();
    loop {
        // Look up to LOOK frames ahead, fewer for very large pictures so memory stays bounded.
        let depth = if size.0 == 0 { 1 } else { (LOOK * 1920 * 1088 / (size.0 * size.1)).clamp(2 * h264::GROUP, LOOK) };
        while open && queue.len() < depth {
            let Some(f) = rx.recv().ok().and_then(|f| f.recv().ok()) else { open = false; break }; let (y, w, h, mut low) = f.map_err(|e| format!("frame {n}: {e}"))?;
            if n == 0 { if w % 2 != 0 || h % 2 != 0 { return Err(format!("frame size {w}x{h}: width and height must be even for yuv420p")) } size = (w, h) }
            if (w, h) != size { return Err(format!("frame {n} is {w}x{h}, but the video is {}x{}", size.0, size.1)) }
            let mut fresh = false; let cut = queue.back().map(|p| (&p.pic, &p.low)).or(prev.as_ref().map(|p| (&p.0, &p.1))).is_none_or(|(p, l)| { low.track(l); let new = low.novelty(); fresh = new > 0.8 && scene_change(p, &y); fresh && n - at >= 12 }); if cut { at = n }
            queue.push_back(Ahead { pic: Arc::new(y), low, cut, fresh }); n += 1;
        }
        if queue.is_empty() { break }
        let (w, h) = size; if st.is_none() {
            let (color, full_range, sar) = match &demux { Some((_, p)) => (p.color, p.full, p.sar), None => ([2, 2, if matches!(j.input, Input::Raw(_, Pix::Yuv420, ..)) { 2 } else { 5 }], false, (1, 1)) };
            let e = Encoder::new(Config { width: w, height: h, fps: j.fps, crf: j.crf, keyint: j.gop, threads: j.threads, full_range, color, sar, fast: j.fast, verify: false });
            let (s, p) = e.headers(); let t = mp4::Track { entry: mp4::avc1(w as u16, h as u16, sar, &s, &p), timescale: j.fps.0 * mult, w: (w as u64 * sar.0 as u64 / sar.1 as u64).clamp(1, 65535) as u16, h: h as u16, media_start: dur as i64 };
            st = Some((e, mp4::Writer::create(&j.out, t, j.faststart).map_err(|e| format!("{}: {e}", j.out))?)); *started = true;
        }
        let (e, m) = st.as_mut().unwrap(); if queue[0].cut { e.cut() } let key = e.room() == 1;
        let most = e.room().min(queue.len()).min((1..queue.len()).find(|&i| queue[i].cut).unwrap_or(usize::MAX)); let g = group(&queue, most);
        let end = (g..queue.len()).find(|&i| queue[i].cut).unwrap_or(queue.len());
        let plan = look::plan(prev.as_ref().map(|p| &p.1), &queue.iter().take(end).map(|a| &a.low).collect::<Vec<_>>(), g - 1, key, 1.2); let pics: Vec<_> = queue.iter().take(g).map(|a| a.pic.clone()).collect();
        let mut out = e.encode(&pics, plan); for a in queue.drain(..g) { prev = Some((a.pic, a.low)) } if !open && queue.is_empty() { out.extend(e.finish()) }
        // Frames are stored in decoding order; the offset says when to show them.
        for p in out { m.push(&p.data, dur, (p.show + 1 - sent.min(p.show + 1)) as i32 * dur as i32, p.key).map_err(|e| format!("{}: {e}", j.out))?; sent += 1 }
        if !j.quiet && last.elapsed().as_millis() > 500 { let _ = write!(std::io::stderr(), "\rframe {sent}"); last = Instant::now() }
    }
    st.ok_or("no frames in the input")?.1.finish().map_err(|e| format!("{}: {e}", j.out))
}
/// A frame waiting to be encoded. `cut`: it starts a new scene. `fresh`: nothing like the frame before it.
struct Ahead { pic: Arc<Yuv>, low: look::Low, cut: bool, fresh: bool }
const LOOK: usize = 40;
/// How many frames the next group takes: it never spans a sudden change.
fn group(q: &VecDeque<Ahead>, most: usize) -> usize {
    let most = most.min(h264::GROUP); if q[0].fresh { return 1 }
    let most = (1..most).find(|&i| q[i].fresh).unwrap_or(most); let mut sum = 0.;
    (0..most).take_while(|&i| { sum += q[i].low.novelty(); i < 2 || sum < 1.6 }).count().max(1)
}

/// Paths from a concat list. Only `file` lines are understood.
fn concat_list(p: &str) -> Result<Vec<String>, String> {
    let t = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?; let t = t.strip_prefix('\u{feff}').unwrap_or(&t); let dir = std::path::Path::new(p).parent().unwrap_or(std::path::Path::new("")); let mut o = vec![];
    for l in t.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let f = l.strip_prefix("file ").ok_or(format!("concat directive '{l}'"))?.trim(); let f = f.replace("'\\''", "\u{1}"); let f = if f.len() > 1 && f.starts_with('\'') && f.ends_with('\'') { &f[1..f.len() - 1] } else { &f }.replace('\u{1}', "'");
        o.push(dir.join(f).to_string_lossy().into_owned());
    }
    if o.is_empty() { Err("empty concat list".into()) } else { Ok(o) }
}
fn open_copy(j: &Job) -> Result<Vec<mp4::Reader>, String> {
    let l = match &j.input { Input::Concat(p) => concat_list(p)?, Input::Copy(p) => vec![p.clone()], _ => unreachable!() };
    let r = l.iter().map(|p| mp4::Reader::open(p)).collect::<Result<Vec<_>, _>>()?;
    if r.iter().any(|x| x.track != r[0].track) { return Err("segments with different encoder settings".into()) } Ok(r)
}
fn copy(j: &Job, r: Vec<mp4::Reader>) -> Result<(usize, u64), String> {
    let e = |e: std::io::Error| format!("{}: {e}", j.out); let mut w = mp4::Writer::create(&j.out, r[0].track.clone(), j.faststart).map_err(e)?; let mut b = vec![];
    let r = (|| { for mut f in r { for i in 0..f.samples.len() { f.read(i, &mut b).map_err(e)?; let s = f.samples[i]; w.push(&b, s.dur, s.cts, s.key).map_err(e)? } } w.finish().map_err(e) })(); cleanup(j, true, r)
}

fn say(m: &str) { let _ = writeln!(std::io::stderr(), "rempeg: {m}"); }
/// Is `p` this program, directly, through a link or as a copy (the usual way on Windows)?
fn is_me(p: &std::path::Path) -> bool {
    let Ok(me) = std::env::current_exe() else { return false }; if let (Ok(a), Ok(b)) = (me.canonicalize(), p.canonicalize()) { if a == b { return true } }
    let len = |p: &std::path::Path| std::fs::metadata(p).map(|m| m.len()).ok(); len(&me) == len(p) && std::fs::read(&me).ok() == std::fs::read(p).ok()
}

fn fallback(args: &[std::ffi::OsString], why: &str) -> ! {
    let die = |m: &str| -> ! { say(m); std::process::exit(1) };
    if std::env::var_os("REMPEG_NO_FALLBACK").is_some() { die(&format!("not supported natively: {why}")) }
    let exe = find_ffmpeg();
    let Some(exe) = exe else { die(&format!("not supported natively ({why}), and no ffmpeg was found to hand it to")) };
    // Marker stops an endless loop if that ffmpeg is itself a wrapper around rempeg.
    if std::env::var_os("REMPEG_CHILD").is_some() { die("the ffmpeg on PATH leads back to rempeg; set REMPEG_FFMPEG") }
    say(&format!("using ffmpeg for this job ({why})"));
    match std::process::Command::new(&exe).args(args).env("REMPEG_CHILD", "1").status() { Ok(s) => std::process::exit(s.code().unwrap_or(1)), Err(e) => die(&format!("{}: {e}", exe.display())) }
}

fn find_ffmpeg() -> Option<std::path::PathBuf> {
    std::env::var_os("REMPEG_FFMPEG").map(std::path::PathBuf::from).or_else(|| std::env::split_paths(&std::env::var_os("PATH")?).map(|d| d.join(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" })).find(|p| p.is_file() && !is_me(p)))
}

/// Let ffmpeg read and filter, encode the picture here, join it with the sound. `None`: nothing was done, ffmpeg should take the whole job.
fn bridged(p: &bridge::Plan) -> Option<Result<(usize, u64), String>> {
    if std::fs::canonicalize(&p.out).is_ok_and(|o| p.read.windows(2).any(|w| w[0] == "-i" && std::fs::canonicalize(&w[1]).is_ok_and(|i| i == o))) { return Some(Err("input and output are the same file".into())) }
    let exe = find_ffmpeg()?; let tmp = bridge::Temp::new(&p.out); let mut child = match bridge::start(&exe, p) { Ok(c) => c, Err(e) => return Some(Err(e)) };
    let r = (|| {
        let d = match bridge::Demux::open(Box::new(child.stdout.take().unwrap()), &tmp.1) { Ok(d) => d, Err(e) => { let bad = child.wait().is_ok_and(|s| !s.success()); return if bad { Some(Err("ffmpeg could not read the input".into())) } else if p.stdin { Some(Err(e)) } else { None } } };
        let pic = d.pic; let (side, simple) = (d.has_rest(), p.simple && !d.has_rest());
        if pic.w % 2 + pic.h % 2 > 0 { return Some(Err(format!("frame size {}x{}: H.264 needs even sizes; add -vf \"crop=trunc(iw/2)*2:trunc(ih/2)*2\"", pic.w, pic.h))) }
        if pic.fps.0 == 0 || pic.w > 16384 || pic.h > 16384 { return if p.stdin { Some(Err("unusual frame rate or size".into())) } else { None } }
        let video = tmp.0.to_string_lossy().into_owned(); let d = Arc::new(Mutex::new(d));
        let j = Job { input: Input::Raw(String::new(), Pix::Yuv420, pic.w, pic.h), fps: pic.fps, crf: p.crf, gop: p.gop, threads: cores(p.threads), fast: p.fast, faststart: simple && p.join.iter().any(|a| a.ends_with("faststart")), overwrite: true, quiet: p.quiet, out: video };
        let mut started = false; let r = encode_to(&j, Some((d.clone(), pic)), &mut started); let r = match r { Ok(r) => r, Err(e) => { let _ = child.kill(); let failed = child.wait().is_ok_and(|s| s.code().is_some_and(|c| c != 0)); return Some(Err(if failed { "ffmpeg stopped with an error".into() } else { e })) } };
        if !child.wait().is_ok_and(|s| s.success()) { return Some(Err("ffmpeg stopped with an error".into())) }
        if simple { return Some(std::fs::rename(&tmp.0, &p.out).map(|_| r).map_err(|e| format!("{}: {e}", p.out))) }
        let start = d.lock().unwrap().start.unwrap_or(0); Some(bridge::join(&exe, p, &tmp.0, side.then_some(&tmp.1), if side { start } else { 0 }).map(|_| (r.0, std::fs::metadata(&p.out).map_or(r.1, |m| m.len()))))
    })();
    let _ = child.kill(); let _ = child.wait(); tmp.clear(); r
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    if !std::is_x86_feature_detected!("avx2") { say("this build needs a CPU with AVX2"); std::process::exit(1) }
    let raw: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let args: Vec<String> = match raw.iter().map(|a| a.to_str().map(String::from)).collect() { Some(a) => a, None => fallback(&raw, "an argument that is not Unicode") };
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "-help") { let _ = writeln!(std::io::stdout(), "{HELP}"); return }
    if args[0] == "mcp" { return mcp::serve() } if args[0] == "agents" { std::process::exit(mcp::agents(&args[1..])) }
    if args[0] == "--version" { let _ = writeln!(std::io::stdout(), "rempeg {VERSION}"); return }
    let j = match parse(&args) { Ok(j) => j, Err(why) => {
        let p = match bridge::plan(&args) { Ok(p) if std::env::var_os("REMPEG_CHILD").is_none() && std::env::var_os("REMPEG_NO_FALLBACK").is_none() => p, Ok(_) => fallback(&raw, &why), Err(why) => fallback(&raw, &why) };
        if !p.overwrite && std::path::Path::new(&p.out).exists() { say(&format!("{} already exists (use -y to overwrite)", p.out)); std::process::exit(1) }
        if !p.quiet { say("ffmpeg reads the input, rempeg encodes it") } let t = Instant::now(); let Some(r) = bridged(&p) else { fallback(&raw, "input the bridge cannot carry") }; report(&p.out, p.quiet, t, r)
    } };
    let readers = if matches!(j.input, Input::Concat(_) | Input::Copy(_)) { match open_copy(&j) { Ok(r) => Some(r), Err(why) => fallback(&raw, &why) } } else { None };
    let fail = |m: String| -> ! { say(&m); std::process::exit(1) };
    if !j.overwrite && std::path::Path::new(&j.out).exists() { fail(format!("{} already exists (use -y to overwrite)", j.out)) }
    if let Input::Copy(p) = &j.input { if std::fs::canonicalize(p).ok() == std::fs::canonicalize(&j.out).ok() { fail("input and output are the same file".into()) } }
    if let Input::Concat(p) = &j.input { let o = std::fs::canonicalize(&j.out).ok(); if o.is_some() && concat_list(p).unwrap_or_default().iter().any(|f| std::fs::canonicalize(f).ok() == o) { fail("the output is also one of the inputs".into()) } }
    let t = Instant::now(); let r = match readers { Some(r) => copy(&j, r), None => encode(&j) };
    // An image sequence can still go to ffmpeg if its first image is a kind of JPEG we do not read.
    if let (Err(e), Input::JpegSeq(..)) = (&r, &j.input) { if e.starts_with("frame 0: ") { fallback(&raw, e) } }
    report(&j.out, j.quiet, t, r)
}
fn report(out: &str, quiet: bool, t: Instant, r: Result<(usize, u64), String>) -> ! {
    match r { Ok((n, b)) => { if !quiet { let s = t.elapsed().as_secs_f64(); let _ = writeln!(std::io::stderr(), "\r{}: {n} frames, {:.1} MB in {s:.2} s ({:.0} fps)", out, b as f64 / 1e6, n as f64 / s); } std::process::exit(0) } Err(e) => { say(&e); std::process::exit(1) } }
}
