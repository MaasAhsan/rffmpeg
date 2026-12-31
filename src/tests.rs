//! The key test: a real decoder must reproduce our reconstruction bit for bit.
use crate::h264::*;
use crate::*;
use std::process::{Command, Stdio};

fn picture(w: usize, h: usize, t: usize, noise: u32) -> Yuv {
    let mut s = 12345u32.wrapping_add(t as u32 * 7919); let mut rnd = || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
    let mut o = Yuv::new(w, h); let (sw, sh) = (o.w, o.h);
    for y in 0..sh { for x in 0..sw {
        let (fx, fy) = (x as f32 + t as f32 * 1.75, y as f32 - t as f32 * 0.6);
        let mut v = 120. + 60. * (fx * 0.05).sin() + 40. * (fy * 0.08).cos() + if ((fx / 24.) as i32 + (fy / 24.) as i32) & 1 == 0 { 25. } else { 0. };
        if (x as i32 - 40 - 9 * t as i32).abs() < 20 && (y as i32 - 60).abs() < 20 { v = 235. }
        o.y[y * sw + x] = (v + if noise > 0 { (rnd() % noise) as f32 } else { 0. }).clamp(0., 255.) as u8;
    } }
    for y in 0..sh / 2 { for x in 0..sw / 2 { let i = y * sw / 2 + x; o.u[i] = (100 + (x + 2 * t) % 60) as u8; o.v[i] = (90 + (y + t) % 80) as u8 } }
    o
}
fn exact(w: usize, h: usize, crf: f32, threads: usize, keyint: u32, noise: u32, n: usize) {
    exact_pics(w, h, crf, threads, keyint, n, &format!("noise {noise}"), |t| picture(w, h, if t == 5 { 400 } else { t }, noise), |t| t == 9 && noise == 20)
}
fn exact_pics(w: usize, h: usize, crf: f32, threads: usize, keyint: u32, n: usize, what: &str, pic: impl Fn(usize) -> Yuv, cut: impl Fn(usize) -> bool) {
    let mut e = Encoder::new(Config { width: w, height: h, fps: (30, 1), crf, keyint, threads, full_range: false, color: [2, 2, 5], sar: (4, 3), fast: crf as u32 & 1 == 1, verify: true });
    let (s, p) = e.headers(); let mut bs = vec![]; for x in [&s, &p] { bs.extend([0, 0, 0, 1]); bs.extend(x) } let mut want = vec![];
    let mut t = 0;
    let mut add = |v: Vec<Packet>| for p in v { let k = p.data; let mut i = 0; while i < k.len() { let l = u32::from_be_bytes(k[i..i + 4].try_into().unwrap()) as usize; bs.extend([0, 0, 0, 1]); bs.extend(&k[i + 4..i + 4 + l]); i += 4 + l } };
    while t < n {
        if cut(t) { e.cut() }
        let k = e.room().min(n - t); let pics: Vec<std::sync::Arc<Yuv>> = (t..t + k).map(|t| std::sync::Arc::new(pic(t))).collect(); t += k;
        let blocks = w.div_ceil(16) * h.div_ceil(16); let plan = if t & 1 == 0 { Plan::default() } else { Plan { dq: (0..blocks).map(|i| (i * 7 % 11) as f32).collect(), hint: (0..blocks).map(|i| [(i % 40) as i16 * 9 - 180, (i % 17) as i16 * 9 - 72]).collect(), fade: (t % 3 == 0).then_some([(48 + t as i32 % 40, t as i32 % 50 - 25), (127, -128), (t as i32 % 128, 64)]) } };
        add(e.encode(&pics, plan)); let mut r = std::mem::take(&mut e.recon); r.sort_by_key(|r| r.0); for r in r { want.extend(r.1) }
    }
    add(e.finish());
    let f = std::env::temp_dir().join(format!("rempeg-test-{}-{w}x{h}-{crf}-{threads}-{keyint}-{n}.h264", std::process::id())); std::fs::write(&f, &bs).unwrap();
    let o = Command::new("ffmpeg").args(["-v", "warning", "-probesize", "100M", "-i"]).arg(&f).args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]).stdin(Stdio::null()).output().expect("the tests need ffmpeg as reference decoder");
    let _ = std::fs::remove_file(&f); let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.is_empty(), "decoder complained ({w}x{h} crf {crf} thr {threads} {what}): {err}"); assert_eq!(o.stdout.len(), want.len(), "frame count");
    if let Some(i) = (0..want.len()).find(|&i| want[i] != o.stdout[i]) { let fs = w * h * 3 / 2; let r = i % fs; panic!("{w}x{h} crf {crf} thr {threads} {what}: mismatch in frame {} plane {} x {} y {}", i / fs, if r < w * h { 'y' } else { 'c' }, r % w, r / w) }
}
#[test] fn exact_mid() { exact(320, 240, 23., 1, 250, 0, 12) }
#[test] fn exact_threads_noise() { exact(640, 360, 17., 4, 250, 20, 10) }
#[test] fn exact_low_quality() { exact(322, 246, 45., 2, 4, 6, 12) }
#[test] fn exact_high_quality() { exact(176, 144, 1., 1, 250, 90, 10) }
#[test] fn exact_tiny() { exact(16, 16, 20., 4, 3, 8, 10); exact(48, 34, 30., 1, 250, 3, 20) }
#[test] fn exact_sweep() { for c in (3..51).step_by(4) { exact(128, 96, c as f32, 1, 250, 10, 8) } }
/// Outlined shapes moving over flat colour must not leave stray dots behind.
#[test] fn no_stray_pixels() {
    let (w, h) = (640, 480); let n = 16; let pics: Vec<_> = (0..n).map(|t| {
        let mut o = Yuv::new(w, h); o.u.fill(128); o.v.fill(128); let t = t as f32;
        for y in 0..h { for x in 0..w {
            let mut v = 225f32; for k in 0..12 { let k = k as f32; let (cx, cy) = (60. + k * 47. + t * (3.3 + k * 1.7), 70. + (k * 131.) % 330. + t * (k - 5.5) * 1.3); let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                if d < 34. { v = v.min(170. + k * 4.) } v = v.min(30. + 195. * ((d - 34.).abs() - 1.2).clamp(0., 1.)) }
            o.y[y * o.w + x] = v as u8 } }
        std::sync::Arc::new(o) }).collect();
    let mut stray = 0;
    for crf in [12., 17., 22.] {
        let mut e = Encoder::new(Config { width: w, height: h, fps: (30, 1), crf, keyint: 250, threads: 2, full_range: false, color: [2, 2, 5], sar: (1, 1), fast: false, verify: true }); let (mut t, mut got) = (0, vec![]);
        while t < n { let k = e.room().min(n - t); e.encode(&pics[t..t + k], Plan::default()); t += k; let mut r = std::mem::take(&mut e.recon); r.sort_by_key(|r| r.0); got.extend(r.into_iter().map(|r| r.1)) }
        e.finish(); assert_eq!(got.len(), n);
        for (g, p) in got.iter().zip(&pics) { for y in 1..h - 1 { for x in 1..w - 1 {
            let i = y * p.w + x; let c = p.y[i]; if [i - 1, i + 1, i - p.w, i + p.w].iter().all(|&j| p.y[j].abs_diff(c) < 6) && g[y * w + x].abs_diff(c) > 30 { stray += 1 } } } }
    }
    assert!(stray <= 2, "{stray} stray pixels");
}

fn args(s: &str) -> Vec<String> { s.split_whitespace().map(String::from).collect() }
#[test] fn cli_native() {
    let j = parse(&args("-y -v error -f image2pipe -framerate 30 -c:v mjpeg -i - -c:v libx264 -preset medium -crf 17 -pix_fmt yuv420p -r 30 seg.mp4")).unwrap();
    assert_eq!((j.input, j.crf, j.fps, j.overwrite, j.quiet), (Input::JpegPipe("-".into()), 17., (30, 1), true, true));
    assert!(matches!(parse(&args("-f concat -safe 0 -i l.txt -c copy o.mp4")).unwrap().input, Input::Concat(_)));
    assert_eq!(parse_fps("29.97"), Some((30000, 1001)));
}
#[test] fn cli_falls_back() {
    for a in ["-i a.mp4 -i b.wav -c:v copy -c:a aac o.mp4", "-i a.mp3 o.wav", "-i a.mp4 -vf scale=2:2 o.mp4", "-framerate 30 -i f%d.png -pix_fmt yuv420p o.mp4", "-f rawvideo -s 4x4 -r 30 -i - -r 60 o.mp4", "-framerate 30 -i f%d.jpg -c:v libx265 -pix_fmt yuv420p o.mp4", "-framerate 30 -i f%d.jpg -pix_fmt yuv444p o.mp4"] { assert!(parse(&args(a)).is_err(), "{a}") }
}
#[test] fn bridge_plan() {
    let p = |a: &str| bridge::plan(&args(a)); let j = |v: &[String]| v.join(" ");
    let a = p("-y -ss 1 -i a.mp4 -vf scale=640:-2 -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -c:a copy -movflags +faststart o.mp4").unwrap();
    assert_eq!(j(&a.read), "-ss 1 -i a.mp4 -vf scale=640:-2 -c:a copy -sn"); assert_eq!(j(&a.join), "-movflags +faststart"); assert!(a.simple && a.fast && a.overwrite && !a.stdin && a.crf == 18. && a.out == "o.mp4");
    let a = p("-f gif -i - o.mkv").unwrap(); assert!(a.stdin && !a.simple); let a = p("-i a.mkv -map 0 -c:s mov_text o.mp4").unwrap(); assert_eq!(j(&a.read), "-i a.mkv -map 0 -c:s subrip -c:a aac"); assert_eq!(j(&a.join), "-c:s mov_text");
    for a in ["-i a.mp4 -c:v libx265 o.mp4", "-i a.mp4 -c copy o.mp4", "-i a.mp4 -b:v 5M o.mp4", "-i a.mp4 -pix_fmt yuv444p o.mp4", "-i a.mp4 -vn o.mp4", "-i a.mp4 o.gif", "-i a.mp4 o.webm", "-i a.mp4 a.mp4 b.mp4", "-i a.mp4 f%d.png", "-i a.mp4 -x264-params ref=1 o.mp4", "-i a.mp4 -f mpegts o.ts", "-i a.mp4 -c:v libx264 -f mpegts udp://x", "a.mp4", "-i a.mp4 -crf"] { assert!(p(a).is_err(), "{a}") }
    for (ns, r) in [(33333333, (30, 1)), (33366666, (30000, 1001)), (41708333, (24000, 1001)), (80000000, (25, 2)), (16683333, (60000, 1001)), (6944444, (144, 1)), (66666666, (15, 1))] { assert_eq!(bridge::rate(ns), Some(r), "{ns}") } assert_eq!(bridge::rate(0), None);
}
#[test] fn damaged_stream() {
    let d = ffmpeg_make("-f lavfi -i testsrc2=s=64x48:r=25 -f lavfi -i sine -t 1 -c:v rawvideo -pix_fmt yuv420p -c:a aac", "mkv"); let side = std::env::temp_dir().join(format!("rempeg-test-{}-side.mkv", std::process::id()));
    let run = |v: &[u8]| -> Result<usize, String> { let mut x = bridge::Demux::open(Box::new(std::io::Cursor::new(v.to_vec())), &side)?; let mut n = 0; while let Some(f) = x.next()? { assert_eq!(f.len(), x.pic.w * x.pic.h * 3 / 2); n += 1 } Ok(n) };
    assert_eq!(run(&d), Ok(25)); mangle(&d[..60000.min(d.len())], 3000, |v| { let _ = run(v); }); let _ = std::fs::remove_file(&side);
}
/// A whole job through the bridge: filter, sound, and the same length and rate as asked for.
#[test] fn bridge_job() {
    let dir = std::env::temp_dir().join(format!("rempeg-test-{}-job", std::process::id())); std::fs::create_dir_all(&dir).unwrap(); let f = |n: &str| dir.join(n).to_string_lossy().into_owned();
    std::fs::write(f("a.mkv"), ffmpeg_make("-f lavfi -i testsrc2=s=128x96:r=24 -f lavfi -i sine -t 2 -c:v ffv1 -c:a flac", "mkv")).unwrap();
    let a: Vec<String> = ["-y", "-v", "error", "-i", &f("a.mkv"), "-vf", "hflip,scale=64:48", "-c:v", "libx264", "-crf", "20", &f("o.mp4")].iter().map(|s| s.to_string()).collect(); let p = bridge::plan(&a).unwrap(); assert_eq!(bridged(&p).unwrap().unwrap().0, 48);
    let o = Command::new("ffprobe").args(["-v", "error", "-show_entries", "stream=codec_name,width,height,r_frame_rate", "-of", "csv=p=0", &f("o.mp4")]).output().unwrap(); assert_eq!(String::from_utf8_lossy(&o.stdout).split_whitespace().collect::<Vec<_>>(), ["h264,64,48,24/1", "aac,0/0"]);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2, "working files left behind"); let _ = std::fs::remove_dir_all(&dir);
}
#[test] fn json() {
    use json::Json; let t = r#"{"a":[1,-2.5e3,true,null,"x\n\"\u00e9\ud83d\ude00"],"b":{}}"#; let j = Json::parse(t).unwrap(); assert_eq!(j.to_string(), "{\"a\":[1,-2500,true,null,\"x\\n\\\"é😀\"],\"b\":{}}"); assert_eq!(Json::parse(&j.to_string()).unwrap(), j);
    for b in ["", "{", "[1,]", "{\"a\"}", "\"\\u12\"", "nul", "1 2", "\"\u{1}\"", "\"\\ud800\\u\""] { assert!(Json::parse(b).is_err(), "{b}") } assert!(Json::parse(&"[".repeat(100000)).is_err()); mangle(t.as_bytes(), 20000, |v| { let _ = Json::parse(&String::from_utf8_lossy(v)); });
}
#[test] fn tool_server() {
    use json::Json; let ask = |t: &str| mcp::answer(&Json::parse(t).unwrap()).unwrap(); assert_eq!(mcp::base64(b"any carnal pleas"), "YW55IGNhcm5hbCBwbGVhcw==");
    assert_eq!(ask(r#"{"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#).unwrap().get("protocolVersion").str(), Some("2025-06-18")); assert_eq!(ask(r#"{"method":"nope"}"#).unwrap_err().0, -32601);
    assert_eq!(ask(r#"{"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"1900-01-01"}}}"#).unwrap_err().0, -32022); assert_eq!(ask(r#"{"method":"server/discover"}"#).unwrap().get("resultType").str(), Some("complete"));
    let d = std::env::temp_dir().join(format!("rempeg-test-{}-frames", std::process::id())); std::fs::create_dir_all(&d).unwrap(); let dir = d.to_str().unwrap(); for i in 8..12 { std::fs::write(d.join(format!("f{i:04}.png")), "x").unwrap() }
    let (p, n) = mcp::folder(dir).unwrap(); assert!(p.ends_with("f%04d.png") && n == 8, "{p} {n}"); let r = |t: &str| mcp::render(&Json::parse(&t.replace('@', &dir.replace('\\', "\\\\"))).unwrap()).map(|r| r.0.join(" "));
    let v = r(r#"{"input":"@","output":"@/o.mp4","fps":24,"width":641}"#).unwrap(); assert!(v.contains("-framerate 24 -start_number 8 -i") && v.contains("scale=640:-2,scale=trunc") && v.contains("bt709"), "{v}");
    for t in [r#"{"input":"f.mp4","output":"@/o.mp4"}"#, r#"{"input":"@/f0008.png","output":"@/o.mp4"}"#, r#"{"input":"@","output":"@/o.gif"}"#, r#"{"input":"@","output":"@/f0009.png"}"#, r#"{"input":"@","output":"@/o.mp4","quality":99}"#, r#"{"input":"@/none.mp4","output":"@/o.mp4"}"#] { assert!(r(t).is_err(), "{t}") }
    std::fs::write(d.join("f0013.png"), "x").unwrap(); assert!(mcp::folder(dir).unwrap_err().contains("12 is missing")); let _ = std::fs::remove_dir_all(&d);
}
#[test] fn broken_jpeg_is_an_error() {
    assert!(jpeg::decode(&[0xff, 0xd8, 0xff, 0xda, 0, 2], false).is_err()); assert!(jpeg::decode(b"hello", false).is_err()); assert!(next_jpeg(&mut &[0xffu8, 0xd8, 0xff][..]).is_err()); assert!(next_jpeg(&mut &[][..]).unwrap().is_none());
}

/// Damaged input must give an error or a picture, never a crash or a hang.
fn mangle(d: &[u8], n: usize, mut f: impl FnMut(&[u8])) {
    let mut s = 0x9e3779b9u32; let mut r = |m: usize| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s as usize % m };
    for i in 0..n { let mut v = d.to_vec(); for _ in 0..1 + r(6) { let at = r(v.len()); match r(4) { 0 => v[at] = r(256) as u8, 1 => v[at] = 0xff, 2 => { let e = (at + 4).min(v.len()); v[at..e].fill(if i & 1 == 0 { 0xff } else { 0 }) } _ => if i % 5 == 0 { v.truncate(at.max(1)) } else { v[at] ^= 1 << r(8) } } } f(&v) }
}
fn ffmpeg_make(args: &str, ext: &str) -> Vec<u8> {
    let f = std::env::temp_dir().join(format!("rempeg-test-{}-{}.{ext}", std::process::id(), args.len()));
    assert!(Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args.split_whitespace()).arg(&f).stdin(Stdio::null()).status().unwrap().success()); let d = std::fs::read(&f).unwrap(); let _ = std::fs::remove_file(&f); d
}
#[test] fn damaged_jpeg() {
    let d = ffmpeg_make("-f lavfi -i testsrc2=s=64x48 -frames:v 1 -q:v 3 -pix_fmt yuvj420p", "jpg");
    assert!(jpeg::decode(&d, false).is_ok()); assert!(jpeg::decode(&d[..d.len() / 2], false).is_err());
    let head = d.windows(2).position(|w| w == [0xff, 0xda]).unwrap() + 14;
    mangle(&d, 20000, |v| { let _ = jpeg::decode(v, false); let _ = next_jpeg(&mut &v[..]); });
    mangle(&d[..head], 20000, |v| { let mut v = v.to_vec(); v.extend(&d[head..]); let _ = jpeg::decode(&v, false); });
}
#[test] fn damaged_mp4() {
    let d = ffmpeg_make("-f lavfi -i testsrc2=s=64x48:r=25 -t 1 -c:v libx264 -pix_fmt yuv420p", "mp4"); let f = std::env::temp_dir().join(format!("rempeg-test-{}-bad.mp4", std::process::id())); let p = f.to_str().unwrap();
    std::fs::write(&f, &d).unwrap(); assert_eq!(mp4::Reader::open(p).unwrap().samples.len(), 25);
    let at = d.windows(4).position(|w| w == b"moov").unwrap() - 4;
    mangle(&d[at..], 3000, |v| { let mut b = d[..at].to_vec(); b.extend(v); std::fs::write(&f, &b).unwrap(); if let Ok(mut r) = mp4::Reader::open(p) { let mut o = vec![]; for i in 0..r.samples.len() { r.read(i, &mut o).unwrap() } } });
    let _ = std::fs::remove_file(&f);
}
#[test] fn cli_edge_cases() {
    for a in ["-framerate 30 -i a%%d.jpg -pix_fmt yuv420p o.mp4", "-f rawvideo -pix_fmt rgb24 -s 5x4 -i - -pix_fmt yuv420p o.mp4", "-r 60 -i a.mp4 -c copy o.mp4", "-framerate 1/0 -i f%d.jpg -pix_fmt yuv420p o.mp4", "-framerate 4000000000 -i f%d.jpg -pix_fmt yuv420p o.mp4", "-i", "-crf", ""] { assert!(parse(&args(a)).is_err(), "{a}") }
    assert_eq!((parse_fps("12.5"), parse_fps("60/2"), parse_fps("nan"), parse_fps("0")), (Some((25, 2)), Some((30, 1)), None, None));
    assert_eq!(pattern("a/f%04d.jpg"), Some(("a/f", 4, ".jpg"))); assert!(parse(&args("-threads 2 -framerate 30 -i f%d.jpg -pix_fmt yuv420p o.mp4")).is_ok());
    let mut two = vec![0u8, 10]; assert!(next_jpeg(&mut &two[..]).unwrap().is_none()); two.push(b'x'); assert!(next_jpeg(&mut &two[..]).is_err());
}

/// Random sizes, settings and nasty content for SOAK seconds: `SOAK=60 cargo test --release soak -- --ignored`.
#[test] #[ignore] fn soak() {
    let secs = std::env::var("SOAK").ok().and_then(|s| s.parse().ok()).unwrap_or(20); let t0 = Instant::now(); let mut runs = 0;
    let mut s = std::env::var("SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(1u32).wrapping_mul(2654435761) | 1; let mut r = move |m: usize| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s as usize % m };
    while t0.elapsed().as_secs() < secs {
        let (w, h) = match r(6) { 0 => (2 + 2 * r(20), 2 + 2 * r(20)), 1 => (2048 + 2 * r(900), 2 + 2 * r(40)), 2 => (2 + 2 * r(40), 1500 + 2 * r(500)), _ => (2 + 2 * r(330), 2 + 2 * r(250)) };
        let (crf, threads, keyint, kind, n) = (r(510) as f32 / 10., 1 + r(9), 1 + r(12) as u32, r(6), 3 + r(8)); let step = (r(120) as i32 - 60, r(120) as i32 - 60);
        let mut noise: Vec<u8> = (0..4096).map(|_| r(256) as u8).collect(); if kind == 1 { noise.iter_mut().for_each(|v| *v = if *v > 127 { 255 } else { 0 }) }
        let pic = |t: usize| { let mut o = Yuv::new(w, h); let (sw, sh) = (o.w, o.h); let px = |x: usize, y: usize, p: usize| -> u8 { let (x, y) = ((x as i32 + step.0 * t as i32) as usize, (y as i32 + step.1 * t as i32) as usize); match kind {
                0 | 1 => noise[(x.wrapping_mul(31) ^ y.wrapping_mul(977) ^ t.wrapping_mul(7919) ^ p * 13) & 4095], // fresh noise in every frame
                2 => noise[((x / 8 & 63) << 6 | (y / 8 & 63)) & 4095], 3 => if (x / 3 + y / 5 + t) & 1 == 0 { 255 } else { 0 }, 4 => [0, 255, 16, 235][(t / 2 + p) & 3], _ => (x.wrapping_mul(3).wrapping_add(y.wrapping_mul(2)) >> 2) as u8 } };
            for y in 0..sh { for x in 0..sw { o.y[y * sw + x] = px(x, y, 0) } } for y in 0..sh / 2 { for x in 0..sw / 2 { o.u[y * sw / 2 + x] = px(x, y, 1); o.v[y * sw / 2 + x] = px(x, y, 2) } } o };
        exact_pics(w, h, crf, threads, keyint, n, &format!("kind {kind} keyint {keyint} step {step:?}"), pic, |t| t % 7 == 5 && kind == 4); runs += 1;
    }
    println!("{runs} random clips matched");
}
/// Check real footage: `RAW=clip.yuv SIZE=1080x1920 CRF=17 cargo test --release footage -- --ignored`.
#[test] #[ignore] fn footage() {
    let v = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into()); let size = v("SIZE", "1080x1920"); let (w, h) = size.split_once('x').map(|(w, h)| (w.parse::<usize>().unwrap(), h.parse::<usize>().unwrap())).unwrap();
    let d = std::fs::read(v("RAW", "clip.yuv")).unwrap(); let fs = w * h * 3 / 2; let n = v("FRAMES", "12").parse::<usize>().unwrap().min(d.len() / fs);
    exact_pics(w, h, v("CRF", "17").parse().unwrap(), 4, 250, n, "footage", |t| raw_frame(&d[t * fs..][..fs], Pix::Yuv420, w, h), |_| false);
}
