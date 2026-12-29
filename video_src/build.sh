#!/bin/bash
# voice (tts.py) -> scenes (Manim) -> one mp4
cd "$(dirname "$0")"
for s in A B C D E G; do (OMP_NUM_THREADS=2 .venv/bin/python -W ignore -m manim render -r 1920,1080 --fps 30 --disable_caching --media_dir media_h scenes.py $s > log_$s.txt 2>&1 || echo "FAILED $s") & done; wait
for s in A B C D E G; do echo "file 'media_h/videos/scenes/1080p30/$s.mp4'"; done > list.txt
ffmpeg -v error -y -f concat -safe 0 -i list.txt -c:v libx264 -crf 18 -preset fast -pix_fmt yuv420p -af loudnorm=I=-16:TP=-1.5 -ar 48000 -c:a aac -b:a 160k -movflags +faststart fynmen_demo.mp4
ffprobe -v error -show_entries format=duration,size:stream=codec_name,width,height,duration -of default=nw=1 fynmen_demo.mp4
