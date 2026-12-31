#!/usr/bin/env python3
"""Compare rempeg with ffmpeg's libx264 on your own clips.

    python3 bench/bench.py target/release/rempeg clip1.mp4 clip2.mov raw.yuv:1920x1080 ...

Uses the first 48 frames of each clip as raw frames, so only encoding is measured. Prints speed (median of 3 at -crf 21) and size at
equal quality against libx264 medium: 0.90 means 10% smaller files for the same PSNR or SSIM. Needs ffmpeg with libx264, and about 1 GB of disk.
"""
import math, os, re, statistics, subprocess as sp, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

FRAMES, CRFS = 48, [17, 21, 25, 29]
TOOLS = [("ffmpeg medium", "ffmpeg", "medium"), ("ffmpeg veryfast", "ffmpeg", "veryfast"), ("rempeg", None, "medium"), ("rempeg -preset veryfast", None, "veryfast")]

def load(arg, tmp):
    path, _, size = arg.partition(":") if arg.split(":")[0].endswith(".yuv") else (arg, "", "")
    name = os.path.splitext(os.path.basename(path))[0]
    if not size: size = sp.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", path], capture_output=True, text=True, check=True).stdout.strip()
    raw = os.path.join(tmp, name + ".yuv"); src = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", size] if path.endswith(".yuv") else []
    sp.run(["ffmpeg", "-v", "error", "-y", *src, "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough", "-frames:v", str(FRAMES), "-f", "rawvideo", "-pix_fmt", "yuv420p", raw], check=True)
    w, h = map(int, size.split("x")); return name, raw, size, os.path.getsize(raw) // (w * h * 3 // 2)

def encode(exe, preset, raw, size, crf, out):
    t = time.time()
    sp.run([exe, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", size, "-r", "30", "-i", raw, "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", out], check=True, stdin=sp.DEVNULL, env={**os.environ, "REMPEG_NO_FALLBACK": "1"})
    return time.time() - t

def quality(raw, size, out):
    r = sp.run(["ffmpeg", "-hide_banner", "-nostats", "-i", out, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", size, "-r", "30", "-i", raw, "-lavfi", "[0:v]split[a][b];[1:v]split[c][d];[a][c]psnr;[b][d]ssim", "-f", "null", "-"], capture_output=True, text=True, stdin=sp.DEVNULL).stderr
    return os.path.getsize(out), float(re.search(r"PSNR y:([0-9.]+)", r)[1]), -10 * math.log10(max(1e-7, 1 - float(re.search(r"SSIM Y:([0-9.]+)", r)[1])))

def ratio(ref, test, k):
    "Mean size ratio over the quality range both cover."
    def at(c, q): return next(a[1] + (q - a[0]) * (b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(c, c[1:]) if q <= b[0] + 1e-9)
    a, b = [sorted((x[k], math.log(x[0])) for x in y) for y in (ref, test)]; lo, hi = max(a[0][0], b[0][0]), min(a[-1][0], b[-1][0])
    return math.exp(sum(at(b, q) - at(a, q) for q in [lo + (hi - lo) * i / 50 for i in range(51)]) / 51) if hi - lo > 0.3 else float("nan")

def main():
    if len(sys.argv) < 3: sys.exit(__doc__)
    exe = os.path.abspath(sys.argv[1]); rows = {t[0]: [] for t in TOOLS}
    print(f"{'clip':<12}{'tool':<26}{'fps':>7}{'PSNR':>8}{'SSIM':>7}   (size at equal quality, ffmpeg medium = 1)")
    for arg in sys.argv[2:]:
        with tempfile.TemporaryDirectory(dir=os.environ.get("BENCH_TMP")) as tmp:
            name, raw, size, n = load(arg, tmp); open(raw, "rb").read(); ref = None
            speed = {t: [] for t, _, _ in TOOLS}
            for _ in range(3):  # one round after another, so that a slow moment of the machine hits every tool alike
                for t, e, p in TOOLS: speed[t].append(n / encode(e or exe, p, raw, size, 21, tmp + "/s.mp4"))
            def one(x):
                t, e, p, c = x; o = f"{tmp}/{t.replace(' ', '')}{c}.mp4"; encode(e or exe, p, raw, size, c, o); return quality(raw, size, o)
            jobs = [(t, e, p, c) for t, e, p in TOOLS for c in CRFS]
            with ThreadPoolExecutor(2) as pool: got = list(pool.map(one, jobs))
            for i, (t, _, _) in enumerate(TOOLS):
                q = got[i * 4:i * 4 + 4]; ref = ref or q; r = (statistics.median(speed[t]), ratio(ref, q, 1), ratio(ref, q, 2)); rows[t].append(r); print(f"{name:<12}{t:<26}{r[0]:7.0f}{r[1]:8.2f}{r[2]:7.2f}", flush=True)
    print()
    for t, v in rows.items():
        m = [math.exp(statistics.fmean(math.log(x[i]) for x in v if x[i] == x[i])) for i in range(3)]; print(f"{'MEAN':<12}{t:<26}{m[0]:7.0f}{m[1]:8.2f}{m[2]:7.2f}")
if __name__ == "__main__": main()
