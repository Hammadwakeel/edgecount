#!/usr/bin/env bash
# Assemble media/demo.mp4 (H.264, 1280x720, 30 fps) and media/demo.gif (10 s) from the annotated
# Jetson outputs of configs/demo_corridor.yaml and configs/demo_atrium.yaml. Needs ffmpeg.
set -euo pipefail
A=${A:-runs/demo_corridor/corridor_annotated.mp4}
B=${B:-runs/demo_atrium/atrium_annotated.mp4}
B_SECONDS=${B_SECONDS:-36}
mkdir -p media
ffmpeg -loglevel error -y -i "$A" -t "$B_SECONDS" -i "$B" -filter_complex \
  "[0:v]fps=30,scale=1280:720:flags=lanczos,setsar=1[a];[1:v]fps=30,scale=1280:720:flags=lanczos,setsar=1[b];[a][b]concat=n=2:v=1:a=0[v]" \
  -map "[v]" -c:v libx264 -preset slow -crf 25 -pix_fmt yuv420p -movflags +faststart media/demo.mp4
ffmpeg -loglevel error -y -t 10 -i "$A" -vf \
  "fps=10,scale=720:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4" \
  media/demo.gif
ls -la media/demo.mp4 media/demo.gif
ffprobe -v error -show_entries format=duration:stream=codec_name,width,height,r_frame_rate -of compact media/demo.mp4
