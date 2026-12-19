#!/usr/bin/env bash
# Turn one or more camera videos into a Karstos dataset (images + cameras.yaml + frames.csv).
#   bash scripts/video_to_dataset.sh --out data/shelf --fps 2 --hfov 70 cam0=left.mov cam1=right.mov
# Videos recorded at the same time (a rig, or a phone + CCTV clip) share timestamps, so frames
# are matched across cameras within --window seconds by karstos_map.
# Intrinsics are approximated from the horizontal field of view; calibrate later for best accuracy
# (iPhone main camera ~ 70 deg in video mode, ultra-wide ~ 110 deg; CCTV: check the lens spec).
# No VIO priors here: the map has arbitrary scale. The ARKit capture app adds metric priors.
set -eo pipefail  # no -u: bash 3.2 (macOS) treats empty arrays as unset
OUT="" FPS=2 HFOV=70 MAXW=1280
specs=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT=$2; shift 2 ;;
    --fps) FPS=$2; shift 2 ;;
    --hfov) HFOV=$2; shift 2 ;;
    --max-width) MAXW=$2; shift 2 ;;
    *=*) specs+=("$1"); shift ;;
    *) echo "unknown arg $1"; exit 1 ;;
  esac
done
[[ -n "$OUT" && ${#specs[@]} -gt 0 ]] || { echo "usage: $0 --out DIR [--fps 2] [--hfov 70] cam0=video.mp4 ..."; exit 1; }
command -v ffmpeg >/dev/null || { echo "install ffmpeg: brew install ffmpeg"; exit 1; }

mkdir -p "$OUT/images"
echo "%YAML:1.0" > "$OUT/cameras.yaml"
echo "---" >> "$OUT/cameras.yaml"
echo "cameras:" >> "$OUT/cameras.yaml"
echo "frame_id,camera_id,timestamp,image,has_prior,px,py,pz,qw,qx,qy,qz" > "$OUT/frames.csv"
fid=0
for spec in "${specs[@]}"; do
  cam=${spec%%=*}
  vid=${spec#*=}
  ffmpeg -loglevel error -y -i "$vid" -vf "fps=$FPS,scale='min($MAXW,iw)':-2" -q:v 2 "$OUT/images/${cam}_%05d.jpg"
  first=$(ls "$OUT/images/${cam}_"*.jpg | head -1)
  dims=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0:s=x "$first")
  w=${dims%x*}
  h=${dims#*x}
  fx=$(awk -v w="$w" -v f="$HFOV" 'BEGIN{pi=atan2(0,-1); printf "%.3f", (w/2)/(sin(f*pi/360)/cos(f*pi/360))}')
  cat >> "$OUT/cameras.yaml" <<EOF
   - { id: "$cam", width: $w, height: $h, fx: $fx, fy: $fx, cx: $(awk -v w="$w" 'BEGIN{print w/2}'), cy: $(awk -v h="$h" 'BEGIN{print h/2}'), k1: 0., k2: 0., p1: 0., p2: 0., k3: 0. }
EOF
  i=0
  for img in "$OUT/images/${cam}_"*.jpg; do
    ts=$(awk -v i="$i" -v f="$FPS" 'BEGIN{printf "%.3f", i/f}')
    echo "$fid,$cam,$ts,images/$(basename "$img"),0" >> "$OUT/frames.csv"
    fid=$((fid + 1))
    i=$((i + 1))
  done
  echo "$cam: $i frames (${w}x${h}, fx~$fx)"
done
echo "dataset ready: $OUT  ->  karstos_map --data $OUT --out out/$(basename "$OUT") --auto-focal --dense"
