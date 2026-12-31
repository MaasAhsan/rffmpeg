//! `rempeg mcp`: a tool server for AI agents (Model Context Protocol over standard input and output).
//! Speaks the 2026-07-28 protocol, where every request stands alone, and the older ones that open with `initialize`.
use crate::json::{obj, Json};
use std::collections::HashMap;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{atomic::{AtomicU32, Ordering}, Arc, Mutex};
use std::time::{Duration, Instant};

const NEW: &str = "2026-07-28"; const OLD: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
/// Some agents give up on a call after 60 s, so a long render becomes a job that is asked about again.
const WAIT: Duration = Duration::from_secs(40);
const ABOUT: &str = "Video rendering and checking. Use render_video to turn image frames or any video into H.264, look_at_video to see the result, compare_videos to measure quality, and run_command for any other ffmpeg-style job. Give absolute paths. A long render returns a job number: call job_status until it is done.";

struct Job { child: Child, dir: PathBuf, log: PathBuf, out: Option<PathBuf>, start: Instant, done: Option<(bool, String)> }
type Jobs = Arc<Mutex<HashMap<u32, Arc<Mutex<Job>>>>>;
static NEXT: AtomicU32 = AtomicU32::new(1);

fn prop(kind: &str, about: &str) -> Json { obj! { "type" => kind, "description" => about } }
fn tool(name: &str, title: &str, about: &str, props: Vec<(&str, Json)>, need: &[&str], reads: bool) -> Json {
    obj! { "name" => name, "title" => title, "description" => about,
        "inputSchema" => obj! { "type" => "object", "properties" => Json::Obj(props.into_iter().map(|(k, v)| (k.to_string(), v)).collect()), "required" => need.iter().map(|&n| n.into()).collect::<Vec<Json>>(), "additionalProperties" => false },
        "annotations" => obj! { "readOnlyHint" => reads, "destructiveHint" => !reads, "openWorldHint" => name == "run_command" } }
}
fn tools() -> Json {
    let s = |a: &str| prop("string", a); let n = |a: &str| prop("number", a); let b = |a: &str| prop("boolean", a);
    vec![
        tool("render_video", "Render a video", "Make an H.264 video (mp4, mov, mkv, ts or flv) from a folder of frames, a numbered sequence, one picture, or any video file. Sound of a video input is kept.", vec![
            ("input", s("Absolute path: a folder of numbered images, a pattern such as /work/f%04d.png, a picture, or a video")), ("output", s("Absolute path of the video to write")),
            ("fps", n("Frames per second. Default 30 for images; a video keeps its own rate")), ("audio", s("Absolute path of a sound file to put under the picture; the shorter of the two ends the video")),
            ("quality", n("0 to 51, lower is better and larger. 17 near-lossless look, 20 default, 25 small")), ("fast", b("Spend less time, make a somewhat larger file")),
            ("width", n("Scale to this width; the height follows")), ("start", n("Begin at this second of the input")), ("duration", n("Length in seconds. Needed for one picture without sound")),
            ("filter", s("ffmpeg video filters, for example fade=in:0:15,hue=s=0")), ("overwrite", b("Replace an existing output file"))], &["input", "output"], false),
        tool("run_command", "Run an ffmpeg-style command", "Run rempeg with ffmpeg's own arguments, for whatever render_video does not cover: overlays, subtitles, joining, GIF, other codecs, sound only. Needs ffmpeg installed for everything but JPEG or raw frames to mp4.", vec![
            ("arguments", obj! { "type" => "array", "items" => obj! { "type" => "string" }, "description" => "The arguments after the word ffmpeg, one per item. Existing files are only replaced with -y" }), ("working_directory", s("Absolute path that relative names start from"))], &["arguments", "working_directory"], false),
        tool("job_status", "Check a running job", "Wait up to 40 seconds for a job that render_video or run_command left running, and say how it went.", vec![("job", n("Job number")), ("stop", b("Stop the job instead"))], &["job"], false),
        tool("look_at_video", "See frames of a video", "Return a picture of a video or image: the frame at one moment, or a sheet of evenly spaced frames, so that the result can be checked by eye. Needs ffmpeg.", vec![
            ("path", s("Absolute path")), ("time", n("Second to look at. Leave out for a sheet of the whole video")), ("frames", n("Frames on the sheet, 2 to 16. Default 9"))], &["path"], true),
        tool("probe_media", "Describe a media file", "Streams, codecs, size, rate, length and tags of a file. Needs ffprobe.", vec![("path", s("Absolute path"))], &["path"], true),
        tool("compare_videos", "Measure quality", "Compare a video with the one it was made from: file sizes, PSNR and SSIM. Both need the same size and frame rate. Needs ffmpeg.", vec![("original", s("Absolute path of the original video")), ("encoded", s("Absolute path of the encoded video"))], &["original", "encoded"], true),
    ].into()
}

fn path(a: &Json, k: &str) -> Result<String, String> { let p = a.get(k).str().ok_or(format!("{k} is missing"))?; if !Path::new(p).is_absolute() { return Err(format!("{k} must be an absolute path, got {p}")) } Ok(p.into()) }
fn within(a: &Json, k: &str, lo: f64, hi: f64) -> Result<Option<f64>, String> { match a.get(k) { Json::Null => Ok(None), Json::Num(n) if (lo..=hi).contains(n) => Ok(Some(*n)), v => Err(format!("{k} must be a number from {lo} to {hi}, got {v}")) } }
const PICTURES: [&str; 7] = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"];
fn ext(p: &str) -> String { Path::new(p).extension().map_or(String::new(), |e| e.to_string_lossy().to_ascii_lowercase()) }

/// A folder of numbered pictures as ffmpeg pattern and first number.
pub fn folder(dir: &str) -> Result<(String, u64), String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).map_err(|e| format!("{dir}: {e}"))?.filter_map(|f| f.ok()?.file_name().into_string().ok()).filter(|f| PICTURES.contains(&ext(f).as_str()) && !f.starts_with('.')).collect(); v.sort();
    let split = |f: &str| -> Option<(String, String, String)> { let end = f.rfind(|c: char| c.is_ascii_digit())? + 1; let at = f[..end].rfind(|c: char| !c.is_ascii_digit()).map_or(0, |i| i + f[i..].chars().next().unwrap().len_utf8()); Some((f[..at].into(), f[at..end].into(), f[end..].into())) };
    let first = v.first().ok_or(format!("{dir} holds no pictures"))?; let (pre, _, post) = split(first).ok_or(format!("{first} has no number in its name"))?; let mut nums = vec![]; let mut wide = 0;
    for f in &v { match split(f) { Some((a, n, b)) if a == pre && b == post && n.len() < 16 => { nums.push(n.parse::<u64>().unwrap()); wide = if n.starts_with('0') && n.len() > 1 { n.len() } else { wide } } _ => return Err(format!("{dir} mixes different names: {first} and {f}. Pass a pattern such as {dir}/{pre}%04d{post}")) } }
    nums.sort(); if let Some(w) = nums.windows(2).find(|w| w[1] != w[0] + 1) { return Err(format!("frame {} is missing in {dir}", w[0] + 1)) }
    Ok((Path::new(&dir.replace('%', "%%")).join(format!("{}%{}d{}", pre.replace('%', "%%"), if wide > 0 { format!("0{wide}") } else { String::new() }, post.replace('%', "%%"))).to_string_lossy().into_owned(), nums[0]))
}
/// Arguments for a `render_video` call.
pub fn render(a: &Json) -> Result<(Vec<String>, PathBuf), String> {
    let (mut input, out) = (path(a, "input")?, path(a, "output")?); let mut v: Vec<String> = vec![if a.get("overwrite") == &Json::Bool(true) { "-y" } else { "-n" }.into()]; let mut add = |x: &[&str]| v.extend(x.iter().map(|s| s.to_string()));
    if !matches!(ext(&out).as_str(), "mp4" | "m4v" | "mov" | "mkv" | "ts" | "flv") { return Err("output must end in .mp4, .m4v, .mov, .mkv, .ts or .flv; use run_command for other types".into()) }
    if a.get("overwrite") != &Json::Bool(true) && Path::new(&out).exists() { return Err(format!("{out} already exists; pass overwrite: true to replace it")) }
    let fps = within(a, "fps", 0.1, 480.)?; let (start, length) = (within(a, "start", 0., 1e7)?, within(a, "duration", 0.001, 1e7)?); let audio = a.get("audio").str().map(|_| path(a, "audio")).transpose()?; let mut number = None;
    if Path::new(&input).is_dir() { let (p, n) = folder(&input)?; (input, number) = (p, Some(n)) } else if !input.contains('%') && !Path::new(&input).exists() { return Err(format!("{input} does not exist")) }
    let picture = PICTURES.contains(&ext(&input).as_str()); let single = picture && !input.contains('%'); let jpeg = matches!(ext(&input).as_str(), "jpg" | "jpeg");
    if single && length.is_none() && audio.is_none() { return Err("one picture needs a duration or a sound file".into()) }
    if single { add(&["-loop", "1"]) } if picture { add(&["-framerate", &fps.unwrap_or(30.).to_string()]) } if let Some(n) = number.filter(|&n| n > 1) { add(&["-start_number", &n.to_string()]) }
    if let Some(s) = start.filter(|&s| s > 0.) { if picture { return Err("start works on videos only".into()) } add(&["-ss", &s.to_string()]) }
    add(&["-i", &input]); if let Some(s) = &audio { add(&["-i", s, "-map", "0:v:0", "-map", "1:a:0", "-shortest"]) }
    if let Some(d) = length { add(&["-t", &d.to_string()]) } if let (Some(f), false) = (fps, picture) { add(&["-r", &f.to_string()]) }
    let mut vf = vec![]; if let Some(f) = a.get("filter").str().filter(|f| !f.is_empty()) { vf.push(f.to_string()) } if let Some(w) = within(a, "width", 16., 16384.)? { vf.push(format!("scale={}:-2", w as u32 / 2 * 2)) }
    // RGB pictures have no colour standard of their own: convert them the way players expect of HD video, and say so in the file.
    if picture && (!jpeg || !vf.is_empty()) { vf.push("scale=trunc(iw/2)*2:trunc(ih/2)*2:out_color_matrix=bt709:out_range=tv".into()); vf.push("format=yuv420p".into()); add(&["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]) }
    if !vf.is_empty() { add(&["-vf", &vf.join(",")]) }
    add(&["-c:v", "libx264", "-preset", if a.get("fast") == &Json::Bool(true) { "veryfast" } else { "medium" }, "-crf", &within(a, "quality", 0., 51.)?.unwrap_or(20.).to_string(), "-pix_fmt", "yuv420p"]);
    if matches!(ext(&out).as_str(), "mp4" | "m4v" | "mov") { add(&["-movflags", "+faststart"]) } add(&[&out]); Ok((v, out.into()))
}

fn text(s: String) -> Json { vec![obj! { "type" => "text", "text" => s }].into() }
fn start(args: &[String], dir: &Path, out: Option<PathBuf>, jobs: &Jobs) -> Result<u32, String> {
    // Output goes to a file, not a pipe, so that a long render survives the end of the agent's session.
    let id = NEXT.fetch_add(1, Ordering::Relaxed); let log = std::env::temp_dir().join(format!("rempeg-mcp-{}-{id}.log", std::process::id())); let f = std::fs::File::create(&log).map_err(|e| format!("{}: {e}", log.display()))?;
    let child = Command::new(std::env::current_exe().map_err(|e| e.to_string())?).args(args).current_dir(dir).stdin(Stdio::null()).stdout(f.try_clone().map_err(|e| e.to_string())?).stderr(f).spawn().map_err(|e| format!("{}: {e}", dir.display()))?;
    jobs.lock().unwrap().insert(id, Arc::new(Mutex::new(Job { child, dir: dir.into(), log, out, start: Instant::now(), done: None }))); Ok(id)
}
impl Job {
    /// Stop it and take away its working files, which it can no longer do itself.
    fn stop(&mut self) {
        if !matches!(self.child.try_wait(), Ok(None)) { return } let _ = self.child.kill(); let _ = self.child.wait(); let end = format!(".{}.", self.child.id());
        if let Ok(d) = std::fs::read_dir(&self.dir) { for f in d.flatten() { let n = f.file_name(); let n = n.to_string_lossy(); if n.ends_with(&format!("{end}picture.mp4")) || n.ends_with(&format!("{end}rest.mkv")) { let _ = std::fs::remove_file(f.path()); } } }
    }
}
fn wait(id: u32, jobs: &Jobs, stop: bool) -> Result<Json, String> {
    let job = jobs.lock().unwrap().get(&id).cloned().ok_or(format!("there is no job {id}"))?; let end = Instant::now() + WAIT;
    loop {
        { let mut j = job.lock().unwrap(); if j.done.is_none() { if stop { j.stop() }
            if let Some(s) = if stop { Some(false) } else { j.child.try_wait().map_err(|e| e.to_string())?.map(|s| s.success()) } {
                let raw = std::fs::read(&j.log).unwrap_or_default(); let _ = std::fs::remove_file(&j.log); let said = String::from_utf8_lossy(&raw[raw.len().saturating_sub(6000)..]).trim().to_string();
                let mut t = if stop { "stopped; the output file is incomplete".to_string() } else { format!("{} after {:.1} s", if s { "done" } else { "failed" }, j.start.elapsed().as_secs_f64()) };
                if let (true, Some(o)) = (s, &j.out) { t += &format!("\n{} ({:.2} MB)", o.display(), std::fs::metadata(o).map_or(0, |m| m.len()) as f64 / 1e6) } if !said.is_empty() { t += "\n"; t += &said } j.done = Some((s || stop, t)) } }
            if let Some((ok, t)) = &j.done { return if *ok { Ok(text(t.clone())) } else { Err(t.clone()) } } }
        if Instant::now() > end { return Ok(text(format!("job {id} is still running after {:.0} s. Call job_status with job {id} to wait for it.", job.lock().unwrap().start.elapsed().as_secs_f64()))) }
        std::thread::sleep(Duration::from_millis(15));
    }
}
fn helper(name: &str) -> Result<Command, String> {
    let f = crate::find_ffmpeg().ok_or("this needs ffmpeg, which was not found; install it or name it in REMPEG_FFMPEG")?; let mut c = Command::new(if name == "ffmpeg" { f } else { let p = f.with_file_name(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" }); if p.is_file() { p } else { "ffprobe".into() } });
    c.env("REMPEG_CHILD", "1").stdin(Stdio::null()); Ok(c)
}
fn output(mut c: Command) -> Result<(Vec<u8>, String), String> { let o = c.output().map_err(|e| format!("{}: {e}", c.get_program().to_string_lossy()))?; let e = String::from_utf8_lossy(&o.stderr).trim().to_string(); if o.status.success() { Ok((o.stdout, e)) } else { Err(if e.is_empty() { "it failed without a message".into() } else { e }) } }
fn probe(p: &str) -> Result<String, String> { let mut c = helper("ffprobe")?; c.args(["-v", "error", "-of", "json=compact=1", "-show_entries", "format=format_name,duration,size,bit_rate:format_tags:stream=index,codec_name,codec_type,profile,width,height,pix_fmt,r_frame_rate,nb_frames,duration,sample_aspect_ratio,color_space,color_range,sample_rate,channels:stream_tags=language,rotate"]).arg(p); output(c).map(|o| String::from_utf8_lossy(&o.0).trim().to_string()) }
pub fn base64(d: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; let mut o = String::with_capacity(d.len() / 3 * 4 + 4);
    for c in d.chunks(3) { let v = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32; for i in 0..4 { o.push(if i <= c.len() { T[(v >> (18 - 6 * i) & 63) as usize] as char } else { '=' }) } } o
}
fn call(name: &str, a: &Json, jobs: &Jobs, job: &dyn Fn(u32)) -> Result<Json, String> {
    match name {
        "render_video" => { let (v, out) = render(a)?; let id = start(&v, out.parent().unwrap_or(Path::new("/")), Some(out.clone()), jobs)?; job(id); wait(id, jobs, false) }
        "run_command" => { let Json::Arr(v) = a.get("arguments") else { return Err("arguments must be a list of strings".into()) }; let v: Vec<String> = v.iter().map(|x| x.str().map(String::from)).collect::<Option<_>>().ok_or("arguments must be a list of strings")?;
            if v.first().is_some_and(|x| matches!(x.as_str(), "mcp" | "agents" | "ffmpeg" | "rempeg")) { return Err("give only the arguments that follow the program name".into()) } let v = ["-hide_banner", "-nostats"].map(String::from).into_iter().chain(v).collect::<Vec<_>>(); let id = start(&v, Path::new(&path(a, "working_directory")?), None, jobs)?; job(id); wait(id, jobs, false) }
        "job_status" => wait(within(a, "job", 1., 4e9)?.ok_or("job is missing")? as u32, jobs, a.get("stop") == &Json::Bool(true)),
        "probe_media" => { let j = Json::parse(&probe(&path(a, "path")?)?)?; Ok(text(obj! { "streams" => j.get("streams").clone(), "format" => j.get("format").clone() }.to_string())) }
        "look_at_video" => {
            let p = path(a, "path")?; let info = Json::parse(&probe(&p)?)?; let len: f64 = info.get("format").get("duration").str().and_then(|d| d.parse().ok()).unwrap_or(0.); let mut c = helper("ffmpeg")?; c.args(["-hide_banner", "-v", "error"]); let mut note = String::new();
            let one = "scale='min(1280,iw)':'min(1280,ih)':force_original_aspect_ratio=decrease"; let time = within(a, "time", 0., 1e7)?;
            if let Some(t) = time { if len > 0. && t >= len { return Err(format!("the video is only {len:.2} s long")) } c.args(["-ss", &t.to_string(), "-i", &p, "-vf", one]); note += &format!("frame at {t} s of {len:.2} s") }
            else if len < 0.1 { c.args(["-i", &p, "-vf", one]); }
            else { let n = within(a, "frames", 2., 16.)?.unwrap_or(9.).floor(); let cols = n.sqrt().ceil(); let step = len / n; c.args(["-i", &p, "-vf", &format!("setpts=PTS-STARTPTS,select='gte(t,selected_n*{step:.5})',scale='min(480,iw)':'min(480,ih)':force_original_aspect_ratio=decrease,tile={cols}x{}:nb_frames={n}:padding=4", (n / cols).ceil())]); note += &format!("{n} frames, one every {step:.2} s from the start, left to right then down; length {len:.2} s") }
            c.args(["-frames:v", "1", "-fps_mode", "passthrough", "-c:v", "mjpeg", "-q:v", "3", "-pix_fmt", "yuvj420p", "-f", "image2pipe", "-"]); let d = output(c)?.0; if d.is_empty() { return Err("no frame there".into()) }
            Ok(vec![obj! { "type" => "image", "data" => base64(&d), "mimeType" => "image/jpeg" }, obj! { "type" => "text", "text" => note }].into())
        }
        "compare_videos" => {
            let (o, e) = (path(a, "original")?, path(a, "encoded")?); let mut c = helper("ffmpeg")?; c.args(["-hide_banner", "-nostats", "-i", &e, "-i", &o, "-lavfi", "[0:v]settb=AVTB,setpts=PTS-STARTPTS,split[a][b];[1:v]settb=AVTB,setpts=PTS-STARTPTS,split[c][d];[a][c]psnr;[b][d]ssim", "-f", "null", "-"]);
            let said = output(c)?.1; let find = |k: &str, l: &str| said.lines().filter(|x| x.contains(l)).filter_map(|x| x.split(k).nth(1)?.split_whitespace().next().map(String::from)).next_back().unwrap_or("?".into()); let size = |p: &str| std::fs::metadata(p).map_or(0., |m| m.len() as f64);
            Ok(text(obj! { "original_bytes" => size(&o), "encoded_bytes" => size(&e), "psnr_db" => find("average:", "PSNR"), "ssim" => find("All:", "SSIM") }.to_string()))
        }
        _ => Err(format!("there is no tool {name}")),
    }
}

/// Answer one request. `None` for tool calls, which are answered from their own thread.
pub fn answer(m: &Json) -> Option<Result<Json, (i32, String, Json)>> {
    let p = m.get("params"); let version = p.get("_meta").get("io.modelcontextprotocol/protocolVersion").str(); let info = || obj! { "name" => "rempeg", "title" => "rempeg", "version" => crate::VERSION };
    if let Some(v) = version { if v != NEW && !OLD.contains(&v) { return Some(Err((-32022, "Unsupported protocol version".into(), obj! { "supported" => std::iter::once(NEW).chain(OLD).map(Json::from).collect::<Vec<_>>(), "requested" => v }))) } }
    let fresh = |mut r: Json| { if let (Json::Obj(o), true) = (&mut r, version == Some(NEW) || m.get("method").str() == Some("server/discover")) { o.extend([("resultType".into(), "complete".into()), ("ttlMs".into(), 3.6e6.into()), ("cacheScope".into(), "public".into())]) } r };
    Some(Ok(match m.get("method").str().unwrap_or("") {
        "initialize" => { let want = p.get("protocolVersion").str().unwrap_or(""); obj! { "protocolVersion" => if OLD.contains(&want) { want } else { OLD[0] }, "capabilities" => obj! { "tools" => obj! {} }, "serverInfo" => info(), "instructions" => ABOUT } }
        "server/discover" => fresh(obj! { "supportedVersions" => std::iter::once(NEW).chain(OLD).map(Json::from).collect::<Vec<_>>(), "capabilities" => obj! { "tools" => obj! {} }, "_meta" => obj! { "io.modelcontextprotocol/serverInfo" => info() }, "instructions" => ABOUT }),
        "ping" => obj! {}, "tools/list" => fresh(obj! { "tools" => tools() }), "tools/call" => return None,
        other => return Some(Err((-32601, format!("Method not found: {other}"), Json::Null))),
    }))
}
fn send(out: &Mutex<std::io::Stdout>, m: Json) { let mut o = out.lock().unwrap(); let _ = writeln!(o, "{m}"); let _ = o.flush(); }

pub fn serve() {
    let out = Arc::new(Mutex::new(std::io::stdout())); let jobs: Jobs = Default::default(); let mut input = std::io::stdin().lock();
    // Request id to job, so that a cancelled request stops its render.
    let active: Arc<Mutex<HashMap<String, Option<u32>>>> = Default::default();
    loop {
        let mut line = vec![]; match (&mut input).take(16 << 20).read_until(b'\n', &mut line) { Ok(0) | Err(_) => return, _ => {} } let line = String::from_utf8_lossy(&line); if line.trim().is_empty() { continue }
        let m = match Json::parse(&line) { Ok(m) => m, Err(e) => { send(&out, obj! { "jsonrpc" => "2.0", "id" => Json::Null, "error" => obj! { "code" => -32700., "message" => e } }); continue } };
        let id = m.get("id").clone();
        if m.get("method").str() == Some("notifications/cancelled") { if let Some(Some(j)) = active.lock().unwrap().remove(&m.get("params").get("requestId").to_string()) { if let Some(j) = jobs.lock().unwrap().get(&j) { j.lock().unwrap().stop() } } continue }
        if id == Json::Null { if m.get("method") == &Json::Null { send(&out, obj! { "jsonrpc" => "2.0", "id" => Json::Null, "error" => obj! { "code" => -32600., "message" => "Invalid request" } }) } continue }
        match answer(&m) {
            Some(Ok(r)) => send(&out, obj! { "jsonrpc" => "2.0", "id" => id, "result" => r }),
            Some(Err((c, s, d))) => { let mut e = obj! { "code" => c as f64, "message" => s }; if let (Json::Obj(o), true) = (&mut e, d != Json::Null) { o.push(("data".into(), d)) } send(&out, obj! { "jsonrpc" => "2.0", "id" => id, "error" => e }) }
            None => { let (out, jobs, active, key) = (out.clone(), jobs.clone(), active.clone(), id.to_string()); active.lock().unwrap().insert(key.clone(), None);
                std::thread::spawn(move || { let p = m.get("params"); let r = call(p.get("name").str().unwrap_or(""), p.get("arguments"), &jobs, &|j| { if let Some(x) = active.lock().unwrap().get_mut(&key) { *x = Some(j) } });
                    if active.lock().unwrap().remove(&key).is_none() { return } let (content, bad) = match r { Ok(c) => (c, false), Err(e) => (text(e), true) };
                    let mut r = obj! { "content" => content, "isError" => bad }; if let (Json::Obj(o), true) = (&mut r, p.get("_meta").get("io.modelcontextprotocol/protocolVersion").str() == Some(NEW)) { o.push(("resultType".into(), "complete".into())) }
                    send(&out, obj! { "jsonrpc" => "2.0", "id" => id, "result" => r }) }); }
        }
    }
}

/// `rempeg agents [NAME]`: add the tool server to an agent with that agent's own command, or show how.
pub fn agents(args: &[String]) -> i32 {
    let me = std::env::current_exe().map_or("rempeg".into(), |p| p.to_string_lossy().into_owned()); let me = me.as_str();
    let own: [(&str, &str, Vec<&str>); 4] = [("claude", "Claude Code", vec!["mcp", "add", "--scope", "user", "rempeg", "--", me, "mcp"]), ("codex", "Codex", vec!["mcp", "add", "rempeg", "--", me, "mcp"]), ("gemini", "Gemini CLI", vec!["mcp", "add", "--scope", "user", "rempeg", me, "mcp"]), ("code", "VS Code", vec!["--add-mcp"])];
    let Some(want) = args.first() else {
        println!("Add rempeg's tools to an AI agent:\n"); for (n, title, _) in &own { println!("  rempeg agents {n:<8} {title}") }
        println!("\nCursor (~/.cursor/mcp.json), Claude Desktop, Windsurf, Cline and most others take this in their MCP settings:\n\n{}", obj! { "mcpServers" => obj! { "rempeg" => obj! { "command" => me, "args" => Json::Arr(vec!["mcp".into()]) } } }); return 0 };
    let Some((n, title, v)) = own.into_iter().find(|x| x.0 == want) else { eprintln!("rempeg: unknown agent {want}; run `rempeg agents` for the list"); return 1 };
    let vscode = obj! { "name" => "rempeg", "command" => me, "args" => Json::Arr(vec!["mcp".into()]) }.to_string(); let mut v = v; if n == "code" { v.push(&vscode) }
    // On Windows these commands are often scripts, which only the shell can start.
    let mut c = if cfg!(windows) { let mut c = Command::new("cmd"); c.args(["/c", n]); c } else { Command::new(n) };
    match c.args(&v).status() { Ok(s) if s.success() => { println!("rempeg added to {title}. Restart it to use the tools."); 0 } Ok(_) => { eprintln!("rempeg: {n} reported a problem"); 1 } Err(e) => { eprintln!("rempeg: could not run {n}: {e}"); 1 } }
}
