# rempeg

**R**ust-**E**ngineered **MPEG**. Called rffmpeg up to version 0.3.0; the encoder is unchanged.

A Rust encoder for turning animation frames into H.264 MP4 files, using ffmpeg's command-line style. No library dependencies.

It is not a port of all of FFmpeg. It does these jobs itself:

- a pipe or numbered sequence of baseline JPEG frames to MP4
- raw `yuv420p`, `rgb24`, `bgr24`, `rgba` or `bgra` frames to MP4
- joining or remuxing single-track MP4s with `-c copy`

Every other command (audio, filters, other codecs, PNG input) is passed unchanged to the real `ffmpeg`, with a one-line note on stderr. Set `REMPEG_NO_FALLBACK=1` to get an error instead, or `REMPEG_FFMPEG` to choose which ffmpeg it uses.

[![rempeg and ffmpeg encoding the same 150 frames at real speed](media/race.gif)](media/rempeg-promo.mp4)

The same 150 frames of 1080 × 1920 animation with film grain, `-crf 17`, median of 5 runs on a 4-core cloud machine: rempeg 2.28 s and 8.4 MB, ffmpeg 6.1 at its default preset 8.86 s and 9.6 MB, ffmpeg `veryfast` 3.41 s and 9.9 MB. On clean footage without grain, ffmpeg's files are smaller. Click the picture for the full film with sound (37.5 s).

## Build and use

    cargo build --release
    cargo test --release     # needs ffmpeg, used as the reference decoder
    SOAK=60 cargo test --release soak -- --ignored     # random clips for 60 seconds
    RAW=clip.yuv SIZE=1080x1920 cargo test --release footage -- --ignored     # your own raw yuv420p clip

    ... | target/release/rempeg -y -f image2pipe -framerate 30 -c:v mjpeg -i - -c:v libx264 -crf 17 -pix_fmt yuv420p out.mp4

To use it in a script that calls `ffmpeg`, put a link or copy of it named `ffmpeg` (`ffmpeg.exe` on Windows) in a folder at the front of `PATH`. It skips itself when it looks for the real ffmpeg.

## Platforms

Ready-made programs are in `bin/`.

| File | For | Tested |
|---|---|---|
| `rempeg-linux-x86_64` | Linux | yes |
| `rempeg-windows-x86_64.exe` | Windows | under Wine; output identical to Linux |
| `rempeg-mac-apple-silicon` | macOS 11 or later, M-series | builds; the same code passes all tests on emulated ARM Linux, but it has not been run on a Mac |
| `rempeg-mac-intel` | macOS 10.13 or later, Intel | builds; not run on a Mac |

The programs are not signed by a registered developer. On a Mac, run this once before the first use:

    chmod +x rempeg-mac-*
    xattr -d com.apple.quarantine rempeg-mac-*

On Windows, SmartScreen may ask for confirmation the first time.

## rempeg compared with ffmpeg

**What each one can do**

| | rempeg | ffmpeg |
|---|---|---|
| JPEG or raw frames to H.264 MP4 | yes | yes |
| Joining MP4 clips without re-encoding | yes, one video track | yes, any layout |
| Audio, filters, subtitles, streaming | hands the job to ffmpeg | yes |
| Other codecs and containers | hands the job to ffmpeg | hundreds |
| H.264 speed settings | one | ten presets |
| 8x8 transform and 8x8 intra prediction | yes | yes |
| B-frames, two-pass, bitrate targets | no | yes |
| Size of the program | under 1 MB, one file | tens of MB with its libraries |
| Maturity | new, tested on one kind of footage | decades of use |

**Encoding only**: 150 frames, 1080x1920, stick-figure animation with film grain, `-crf 17`

| Encoder | Time | CPU time | Size | SSIM | PSNR |
|---|---|---|---|---|---|
| rempeg 0.3 | 1.9 s | 6.4 s | 8.4 MB | 0.983 | 45.7 dB |
| rempeg 0.2 | 1.8 s | 5.8 s | 12.7 MB | 0.981 | 46.0 dB |
| ffmpeg ultrafast | 1.8 s | 3.4 s | 17.8 MB | 0.985 | 47.1 dB |
| ffmpeg veryfast | 3.0 s | 9.6 s | 9.9 MB | 0.986 | 45.6 dB |
| ffmpeg medium | 7.6 s | 24.5 s | 9.6 MB | 0.985 | 45.8 dB |

Best of three runs.

**A whole render**: drawing 1,122 frames (37 seconds of video) in a browser and encoding them, four workers at once. rempeg is the average of two runs, ffmpeg one run each

| Encoder | Time | Size |
|---|---|---|
| rempeg 0.3 | 37.5 s | 53.4 MB |
| rempeg 0.2 | 37.3 s | 92.6 MB |
| ffmpeg veryfast | 48.8 s | 61.4 MB |
| ffmpeg medium | 81.0 s | 59.4 MB |

So version 0.3 takes the same time as 0.2 and makes files 42% smaller. It takes less than half the time of `medium`.

**Size at equal quality**, compared with ffmpeg medium at `-crf 18` (1.00 = same size, lower is better), 40 frames of each clip

| Clip | rempeg 0.3, equal PSNR | rempeg 0.3, equal SSIM | ffmpeg veryfast, equal PSNR | ffmpeg veryfast, equal SSIM |
|---|---|---|---|---|
| grain, shot 1 | 0.84 | 1.04 | 1.13 | 0.92 |
| grain, shot 2 | 1.03 | 1.12 | 1.09 | 1.02 |
| grain, shot 3 | 1.03 | 1.26 | 1.22 | 1.07 |
| no grain | 1.60 | 2.10 | 1.21 | 1.20 |

On footage without grain, and at `-crf 24` and above, ffmpeg makes clearly smaller files.

Measured on a 4-core cloud VM (Xeon, 2.3 GHz) with ffmpeg 6.1.1 and libx264. Higher SSIM and PSNR are better. The same `-crf` does not mean the same quality in different encoders, so read size and quality together. Results will differ with other footage and machines.

**Which to use**

- **rempeg** for animation with film grain at high quality (about `-crf 15` to `21`), when many frames have to be encoded quickly.
- **ffmpeg `veryfast` or `medium`** for clean footage without grain, for low bitrates, or when the smallest file matters more than time.
- **ffmpeg `ultrafast`** when CPU time matters most and size does not.
- **ffmpeg** for everything else.

## How it saves space

Film grain is new in every frame, so copying a block from the previous frame copies the wrong grain, and the encoder then pays to correct it.

- For each block it compares three choices (repeat, copy with motion, predict from smooth neighbours) by real error plus estimated bits, and takes the cheapest.
- A block that holds little but grain is predicted from its neighbours straight away, without a motion search. That pays for most of the extra work.
- Errors concentrated in a few pixels count for more than the same error spread out, so no stray dots are left on flat areas.
- 8x8 transforms and 8x8 intra prediction fit large flat shapes better than 4x4.

Version 0.3 also fixes a fault in 0.2: with more than one slice, the adaptive quality was measured from the wrong part of the picture. The videos were valid, but bits were wasted.

## Limits

- 8-bit 4:2:0, progressive, even frame sizes, constant frame rate
- `-preset` is accepted and ignored; no B-frames, two-pass or bitrate targets
- on Intel and AMD it needs a CPU with AVX2 (most since 2013-2015)
- progressive, CMYK and RGB JPEG sequences go to ffmpeg; in a pipe they are an error

## Licence

LGPL-2.1-or-later. See `LICENSE`. The H.264 constant tables were transcribed from FFmpeg's source.
