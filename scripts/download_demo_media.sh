#!/usr/bin/env bash
# Downloads the two Pexels clips used for the demo and the benchmarks into media_in/ (not committed).
# Licence: Pexels License (https://www.pexels.com/license/), see media/SOURCES.md.
set -euo pipefail
mkdir -p media_in
curl -fL -o media_in/pexels_4750076_mall_corridor.mp4 \
  https://videos.pexels.com/video-files/4750076/4750076-hd_1920_1080_25fps.mp4
curl -fL -o media_in/pexels_20597684_mall_atrium.mp4 \
  https://videos.pexels.com/video-files/20597684/20597684-hd_1920_1080_30fps.mp4
ls -la media_in
