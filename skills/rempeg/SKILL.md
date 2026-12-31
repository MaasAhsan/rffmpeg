---
name: rempeg
description: Render, convert, trim, join and check videos with rempeg, a fast H.264 encoder that takes ffmpeg's options. Use when making a video from image frames or an animation, converting or shrinking a video, adding sound, or checking how a rendered video looks and measures.
---

# rempeg

rempeg takes ffmpeg's command line. It encodes H.264 itself and lets the installed ffmpeg read other inputs, run filters and handle sound. Jobs outside that (other encoders, bitrate targets, GIF, 10-bit) go to ffmpeg unchanged.

## With the tools

1. `render_video` for frames, pictures or a video to mp4, mov, mkv, ts or flv. Give absolute paths. `input` may be a folder of numbered images.
2. `look_at_video` on the result, always, before saying it is done. Use `time` to look closely at one moment.
3. `compare_videos` when size or quality matters.
4. `run_command` for everything else, with ffmpeg's own arguments.

If a call answers "still running", call `job_status` with that job number until it is done. Do not start the render again.

## Without the tools

Use the program directly, as `rempeg` or by its path in this plugin's `bin` folder:

    rempeg -y -framerate 30 -i frames/%04d.png -i music.wav -c:v libx264 -crf 18 -pix_fmt yuv420p -shortest out.mp4
    rempeg -y -i in.mov -vf scale=1280:-2 -c:v libx264 -crf 22 -c:a aac out.mp4

An animation renders fastest when frames go straight in, without files:

    node draw.js | rempeg -y -f rawvideo -pix_fmt rgba -s 1920x1080 -r 60 -i - -c:v libx264 -crf 18 -pix_fmt yuv420p out.mp4

## Choosing settings

- Quality (`-crf`): 17 or 18 for a master, 20 to 23 for the web, 26 and up for small previews. Lower is better and larger.
- `-preset veryfast` (or `fast: true`) saves time and makes a larger file at the same quality. The normal mode is right for final output.
- Frame sizes must be even. `-vf "crop=trunc(iw/2)*2:trunc(ih/2)*2"` fixes an odd one.
- Existing files are only replaced when asked: `-y`, or `overwrite: true`.
- For the smallest possible file regardless of time, use ffmpeg with `-c:v libx265` or `-preset veryslow`.
