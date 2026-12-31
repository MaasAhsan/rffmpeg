# rempeg

**R**ust-**E**ngineered **MPEG**. Called rffmpeg up to version 0.3.0.

A fast H.264 encoder in Rust that takes ffmpeg's command line, with no library dependencies. Type `rempeg` where you would type `ffmpeg`:

    rempeg -i anything.mov -vf scale=1280:-2 -c:v libx264 -crf 20 -c:a aac out.mp4
    rempeg -framerate 30 -i frames/%04d.png -i music.wav -c:v libx264 -crf 18 -shortest out.mp4

On 15 clips it encoded 2.3 times as fast as ffmpeg's default setting. At equal quality its files were 3% smaller or 13% larger, depending on the quality measure. [The full results](#benchmark) include the cases where ffmpeg is better.

[![rempeg and ffmpeg encoding the same 150 frames at real speed](media/race.gif)](media/rempeg-promo.mp4)

The film was made with version 0.3.1. It shows 150 frames of 1080 × 1920 animation with film grain at `-crf 17`: rempeg 2.28 s and 8.4 MB, ffmpeg's default 8.86 s and 9.6 MB. Click the picture for the full film with sound.

## What it does

| Job | Who does it |
|---|---|
| JPEG or raw frames to MP4, joining MP4 clips | rempeg alone, nothing else to install |
| Any other input, filters, sound, subtitles, chapters; to mp4, mov, mkv, ts or flv | the installed ffmpeg reads and filters, rempeg encodes the picture |
| Other encoders, bitrate targets, two-pass, 10-bit, 4:4:4, GIF, WebM, streaming | the installed ffmpeg, with your command unchanged |

rempeg says on stderr when it uses ffmpeg. `REMPEG_NO_FALLBACK=1` turns that into an error, and `REMPEG_FFMPEG` names the ffmpeg to use.

To use it in a script that calls `ffmpeg`, put a link or copy of the program named `ffmpeg` (`ffmpeg.exe` on Windows) in a folder at the front of `PATH`. It skips itself when it looks for the real ffmpeg.

## Use it from an AI agent

rempeg has a tool server for AI agents built in (`rempeg mcp`, the Model Context Protocol). An agent can render, look at frames of the result, measure quality against the original, and run any ffmpeg-style command.

| Agent | Install |
|---|---|
| Claude Code | `/plugin install rempeg --marketplace MaasAhsan/rempeg` |
| Codex | `codex plugin marketplace add MaasAhsan/rempeg`, then `codex plugin add rempeg@rempeg` |
| Gemini CLI | `gemini extensions install https://github.com/MaasAhsan/rempeg` |
| Cursor | the repository is also a Cursor plugin; or use the settings below in `~/.cursor/mcp.json` |

With the program already on your computer, `rempeg agents claude`, `codex`, `gemini` or `code` (VS Code) adds it with that agent's own command. Claude Desktop, Windsurf, Cline and most others take this in their MCP settings; `rempeg agents` prints it with the right path:

    {"mcpServers": {"rempeg": {"command": "/path/to/rempeg", "args": ["mcp"]}}}

| Tool | Does |
|---|---|
| `render_video` | a folder of frames, a sequence, a picture or a video to H.264, with sound, scaling, filters and quality |
| `look_at_video` | returns one frame, or a sheet of frames, as a picture |
| `compare_videos` | file sizes, PSNR and SSIM |
| `probe_media` | streams, codecs, size, length |
| `run_command` | any ffmpeg-style command |
| `job_status` | waits for a long render, or stops it |

The plugin also carries a short skill that tells the agent when to use what. Tested by installing it in Claude Code 2.1.358, Codex 0.180.0 and Gemini CLI 0.74.1 on Linux, where each one started the server. The Cursor plugin follows Cursor's documentation but has not been tried in Cursor, and the VS Code command has not been tried either.

## Programs

Ready-made programs are in `bin/`. `bin/rempeg` (`bin/rempeg.cmd` on Windows) picks the right one.

| File | For | Tested |
|---|---|---|
| `rempeg-linux-x86_64` | Linux, glibc 2.17 or later | yes |
| `rempeg-linux-arm64` | Linux on ARM, glibc 2.17 or later | all tests pass on an emulated machine; output identical to x86 |
| `rempeg-windows-x86_64.exe` | Windows | under Wine; output identical to Linux |
| `rempeg-mac-apple-silicon` | macOS 11 or later, M-series | builds, but has not been run on a Mac |
| `rempeg-mac-intel` | macOS 10.13 or later, Intel | builds, but has not been run on a Mac |

The programs are not signed by a registered developer. On a Mac, run this once before the first use:

    chmod +x rempeg-mac-*
    xattr -d com.apple.quarantine rempeg-mac-*

On Windows, SmartScreen may ask for confirmation the first time.

## Build and test

    cargo build --release
    cargo test --release     # needs ffmpeg, used as the reference decoder
    SOAK=60 cargo test --release soak -- --ignored     # random clips for 60 seconds
    RAW=clip.yuv SIZE=1080x1920 cargo test --release footage -- --ignored     # your own raw yuv420p clip

Every encoded picture in the tests must decode to exactly what the encoder expected, bit for bit, in ffmpeg's decoder.

## Benchmark

Version 0.4.0 against ffmpeg 6.1.1 with libx264, on a 4-core cloud machine (Xeon, 2.1 GHz). 48 raw frames of each clip, 720p for the camera clips and Sintel, 1080p for the rest. Speed is frames per second at `-crf 21`, median of 3 runs. Size is measured at equal quality over `-crf 17` to `29`, with ffmpeg's default (`medium`) as 1.00, so 0.90 means a 10% smaller file. PSNR counts raw error; SSIM is closer to what people see.

| Clip | medium, fps | veryfast, fps | rempeg, fps | rempeg size, PSNR | rempeg size, SSIM | veryfast size, PSNR | veryfast size, SSIM |
|---|---|---|---|---|---|---|---|
| ducks on water (camera) | 26 | 87 | 55 | 1.11 | 1.15 | 1.05 | 1.06 |
| park tree (camera) | 41 | 126 | 76 | 1.07 | 1.16 | 1.28 | 1.13 |
| old town pan (camera) | 48 | 139 | 94 | 0.95 | 1.08 | 1.30 | 1.05 |
| toys and calendar (camera) | 46 | 139 | 84 | 0.91 | 1.04 | 1.14 | 1.02 |
| trading floor (camera) | 39 | 127 | 75 | 0.91 | 1.04 | 1.02 | 0.94 |
| Sintel (3D film) | 64 | 121 | 130 | 1.06 | 1.15 | 1.08 | 1.09 |
| title animation | 36 | 85 | 81 | 1.19 | 1.24 | 1.14 | 1.08 |
| typing on a terminal | 52 | 130 | 122 | 0.75 | 1.04 | 0.99 | 0.91 |
| racing bars | 47 | 115 | 128 | 1.14 | 1.36 | 1.24 | 1.20 |
| motion blur | 35 | 89 | 83 | 1.02 | 1.24 | 1.08 | 1.02 |
| split screen | 36 | 100 | 91 | 0.83 | 1.01 | 1.06 | 0.96 |
| end card | 50 | 110 | 111 | 0.93 | 1.25 | 1.14 | 1.05 |
| split screen with grain | 28 | 73 | 79 | 0.82 | 0.99 | 1.35 | 1.04 |
| racing bars with grain | 42 | 99 | 106 | 1.06 | 1.19 | 1.33 | 1.14 |
| stick figure with grain | 22 | 65 | 57 | 0.93 | 1.13 | 1.30 | 1.07 |
| **mean** | **39** | **104** | **89** | **0.97** | **1.13** | **1.16** | **1.05** |

- Against `medium`, rempeg is 2.3 times as fast. Its files are 3% smaller at equal PSNR and 13% larger at equal SSIM.
- Against `veryfast`, rempeg is 14% slower. Its files are 16% smaller at equal PSNR and 8% larger at equal SSIM.
- `rempeg -preset veryfast` reaches 109 fps with sizes of 1.10 (PSNR) and 1.29 (SSIM).

Whole jobs, including reading the input, median of 3 runs:

| Job | Encoder | Time | Size | PSNR | SSIM |
|---|---|---|---|---|---|
| 150 PNG frames, 1080p, `-crf 18` | rempeg | 2.38 s | 1.33 MB | 51.6 dB | 0.9966 |
| | ffmpeg medium | 3.58 s | 1.47 MB | 52.2 dB | 0.9974 |
| | ffmpeg veryfast | 1.85 s | 1.32 MB | 50.5 dB | 0.9969 |
| 12 s of the film above, 1080p60 with sound, `-crf 20` | rempeg | 7.63 s | 3.92 MB | 51.4 dB | 0.9967 |
| | ffmpeg medium | 10.78 s | 3.35 MB | 51.5 dB | 0.9973 |
| | ffmpeg veryfast | 5.80 s | 2.90 MB | 48.4 dB | 0.9961 |

The lead is smaller here because ffmpeg reads the input in both cases.

Run it on your own clips:

    python3 bench/bench.py bin/rempeg clip1.mp4 clip2.mov

**Which to use**

- **rempeg** when frames come straight from a renderer, for text, interface and grain animation, and when `medium` takes too long.
- **ffmpeg `veryfast`** when time matters most, or for the best SSIM for the time.
- **ffmpeg `medium` or slower** when the smallest file at the best visible quality matters more than time.

## How it works

- It looks 40 frames ahead at half size, finds scene cuts and fades, and gives more bits to blocks that later frames copy from.
- Up to three B-frames sit between P-frames. They can copy from both sides and are not copied from themselves.
- Fades are coded as a change of brightness and colour instead of new picture content.
- For each block it compares repeat, motion and prediction from neighbours by real error plus estimated bits, and takes the cheapest.
- For other inputs, one ffmpeg process sends raw frames and finished sound in a single stream. Sound and subtitles are joined with the new picture without being encoded again.

## Limits

- 8-bit 4:2:0, progressive, even frame sizes, constant frame rate
- quality (`-crf`) only; a bitrate target goes to ffmpeg. Two speed modes: `-preset fast` and quicker, and everything else
- on Intel and AMD it needs a CPU with AVX2 (most since 2013-2015)

## Licence

LGPL-2.1-or-later. See `LICENSE`. The H.264 constant tables were transcribed from FFmpeg's source.
