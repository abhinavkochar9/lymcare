#!/bin/bash
# Format test on healthy videos only (Dr. Lee, 16 Dec 2026): a 480x640, 25 frames/s copy of
# each of the 60 healthy recordings, made by cropping the upright 1080x1920 frame to 3:4
# about its centre (1080x1440) and scaling it down, without stretching. The copies stay on
# the research machine, outside git.
FF=~/miniconda3/envs/smolvla/bin/ffmpeg
SRC=~/research/datasets/lymphfit_healthy/videos
DST=~/research/datasets/lymphfit_rerun_pose/healthy_format_test/videos_480x640_25
ENC=${1:-libx264}
n=0
for f in "$SRC"/*/*-video-ACT?.mov; do
  # name the copy by the FOLDER the recording is in, not by the code in its file name:
  # one recording in HLTH-D's folder carries HLTH-C's code (see the status report of 16 Dec)
  pt=$(basename "$(dirname "$f")"); act=${f##*-video-}
  o="$DST/$pt-video-${act%.mov}.mp4"
  [ -s "$o" ] || "$FF" -v error -y -i "$f" -an -vf "crop=iw:iw*4/3,scale=480:640,fps=25,setsar=1" -c:v "$ENC" -pix_fmt yuv420p "$o" </dev/null
  n=$((n+1))
done
echo "made or kept: $n"
