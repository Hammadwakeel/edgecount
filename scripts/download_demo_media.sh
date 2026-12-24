#!/usr/bin/env bash
# Downloads the three Pexels clips used for the demo and the benchmarks into media_in/ (not committed).
# Licence: Pexels License (https://www.pexels.com/license/), see media/SOURCES.md.
set -euo pipefail
mkdir -p media_in
curl -fL -o media_in/pexels_4750076_mall_corridor.mp4 \
  https://videos.pexels.com/video-files/4750076/4750076-hd_1920_1080_25fps.mp4
curl -fL -o media_in/pexels_20597684_mall_atrium.mp4 \
  https://videos.pexels.com/video-files/20597684/20597684-hd_1920_1080_30fps.mp4
curl -fL -o media_in/pexels_6641527_store_entrance_4k.mp4   https://videos.pexels.com/video-files/6641527/uhd_30fps.mp4
# v3 demo / camera simulator use a 1080p H.264 copy of the 4K entrance clip.
if command -v ffmpeg >/dev/null; then
  ffmpeg -loglevel error -y -i media_in/pexels_6641527_store_entrance_4k.mp4 -vf scale=1920:1080     -c:v libx264 -preset veryfast -crf 23 -g 30 -an media_in/pexels_6641527_store_entrance.mp4
fi
ls -la media_in
