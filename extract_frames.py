"""Pull evenly spaced frames out of a phone video.

Usage:
    python extract_frames.py room.mov scene/images --num 20
"""
import argparse
import os

import cv2

# this file was AI generated
p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("out_dir")
p.add_argument("--num", type=int, default=10, help="how many frames to keep")
args = p.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
cap = cv2.VideoCapture(args.video)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if total <= 0:
    raise SystemExit(f"Couldn't read {args.video} (try converting it to .mp4)")

step = max(total // args.num, 1)
saved = 0
for idx in range(0, total, step):
    if saved >= args.num:
        break
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        continue
    cv2.imwrite(os.path.join(args.out_dir, f"{saved:04d}.jpg"), frame)
    saved += 1

print(f"Saved {saved} frames (every {step}th of {total}) to {args.out_dir}")
