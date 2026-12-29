# rffmpeg

A Rust encoder for turning animation frames into H.264 MP4 files, using ffmpeg's command-line style. No library dependencies.

It is not a port of all of FFmpeg. It does these jobs itself:

- a pipe or numbered sequence of baseline JPEG frames to MP4
- raw `yuv420p`, `rgb24`, `bgr24`, `rgba` or `bgra` frames to MP4
- joining or remuxing single-track MP4s with `-c copy`

Every other command (audio, filters, other codecs, PNG input) is passed unchanged to the real `ffmpeg`, with a one-line note on stderr. Set `RFFMPEG_NO_FALLBACK=1` to get an error instead, or `RFFMPEG_FFMPEG` to choose which ffmpeg it uses.

## Build and use

    cargo build --release
    cargo test --release     # needs ffmpeg, used as the reference decoder
    SOAK=60 cargo test --release soak -- --ignored     # random clips for 60 seconds

    ... | target/release/rffmpeg -y -f image2pipe -framerate 30 -c:v mjpeg -i - -c:v libx264 -crf 17 -pix_fmt yuv420p out.mp4

To use it in a script that calls `ffmpeg`, put a link or copy of it named `ffmpeg` (`ffmpeg.exe` on Windows) in a folder at the front of `PATH`. It skips itself when it looks for the real ffmpeg.

## Platforms

Ready-made programs are in `bin/`.

| File | For | Tested |
|---|---|---|
| `rffmpeg-linux-x86_64` | Linux | yes |
| `rffmpeg-windows-x86_64.exe` | Windows | under Wine; output identical to Linux |
| `rffmpeg-mac-apple-silicon` | macOS 11 or later, M-series | builds; the same code passes all tests on emulated ARM Linux, but it has not been run on a Mac |
| `rffmpeg-mac-intel` | macOS 10.13 or later, Intel | builds; not run on a Mac |

The programs are not signed by a registered developer. On a Mac, run this once before the first use:

    chmod +x rffmpeg-mac-*
    xattr -d com.apple.quarantine rffmpeg-mac-*

On Windows, SmartScreen may ask for confirmation the first time.

## rffmpeg compared with ffmpeg

**What each one can do**

| | rffmpeg | ffmpeg |
|---|---|---|
| JPEG or raw frames to H.264 MP4 | yes | yes |
| Joining MP4 clips without re-encoding | yes, one video track | yes, any layout |
| Audio, filters, subtitles, streaming | hands the job to ffmpeg | yes |
| Other codecs and containers | hands the job to ffmpeg | hundreds |
| H.264 speed settings | one | ten presets |
| B-frames, 8x8 transform, two-pass, bitrate targets | no | yes |
| Size of the program | under 1 MB, one file | tens of MB with its libraries |
| Maturity | new, tested on one kind of footage | decades of use |

**Encoding only**: 150 frames, 1080x1920, stick-figure animation with film grain, `-crf 17`

| Encoder | Time | CPU time | Size | SSIM | PSNR |
|---|---|---|---|---|---|
| rffmpeg 0.2 | 1.7 s | 5.6 s | 12.7 MB | 0.981 | 46.0 dB |
| ffmpeg ultrafast | 1.7 s | 3.3 s | 17.8 MB | 0.985 | 47.1 dB |
| ffmpeg veryfast | 2.9 s | 9.4 s | 9.9 MB | 0.986 | 45.6 dB |
| ffmpeg medium | 7.1 s | 23.5 s | 9.6 MB | 0.985 | 45.8 dB |

**A whole render**: drawing 1,122 frames (37 seconds of video) in a browser and encoding them, four workers at once, one run each

| Encoder | Time | Size |
|---|---|---|
| rffmpeg 0.2 | 36.9 s | 92.6 MB |
| ffmpeg veryfast | 44.9 s | 61.4 MB |
| ffmpeg medium | 78.4 s | 59.4 MB |

So rffmpeg took less than half the time of `medium`, with files 56% bigger.

Measured on a 4-core cloud VM (Xeon, 2.3 GHz) with ffmpeg 6.1.1 and libx264. Higher SSIM and PSNR are better. The same `-crf` does not mean the same quality in different encoders, so read size and quality together. Results will differ with other footage and machines.

**Which to use**

- **rffmpeg** when many frames have to be encoded quickly and a larger file is fine, such as drafts or uploads to a site that re-encodes the video anyway.
- **ffmpeg `veryfast`** when size matters: its files are smaller at similar quality, and it is not much slower.
- **ffmpeg `ultrafast`** when CPU time matters most and size does not.
- **ffmpeg** for everything else.

## Limits

- 8-bit 4:2:0, progressive, even frame sizes, constant frame rate
- `-preset` is accepted and ignored; no B-frames, 8x8 transform, two-pass or bitrate targets
- on Intel and AMD it needs a CPU with AVX2 (most since 2013-2015)
- progressive, CMYK and RGB JPEG sequences go to ffmpeg; in a pipe they are an error

## Licence

LGPL-2.1-or-later. See `LICENSE`. The H.264 constant tables were transcribed from FFmpeg's source.
