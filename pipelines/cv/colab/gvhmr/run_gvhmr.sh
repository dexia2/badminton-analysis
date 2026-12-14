#!/bin/bash
# Colab の VM の上で、/content/clips/*.mp4 を順に GVHMR に通し、/content/out/<クリップ名>/ に結果を置く。
# 使い方（VM の上）: bash /content/run_gvhmr.sh [クリップ名 ...]   （省略時はすべて）
# 前提: /content/GVHMR（重み配置済み）、/content/venv（Python 3.10）、/content/gvhmr_to_joints.py
# カメラ固定として -s（DPVO を使わない）で回す。
set -u
cd /content/GVHMR
PY=/content/venv/bin/python
names=("$@")
if [ ${#names[@]} -eq 0 ]; then for f in /content/clips/*.mp4; do names+=("$(basename "$f" .mp4)"); done; fi
for n in "${names[@]}"; do
  v=/content/clips/$n.mp4
  o=/content/out/$n
  mkdir -p "$o"
  fps=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$v" | awk -F/ '{print $1/$2}')
  t0=$(date +%s)
  echo "=== $n fps=$fps start $(date -Is)"
  $PY tools/demo/demo.py --video="$v" --output_root=/content/gvhmr_out -s > "$o/demo.log" 2>&1
  rc=$?
  t1=$(date +%s)
  d=/content/gvhmr_out/$n
  if [ $rc -eq 0 ] && [ -f "$d/hmr4d_results.pt" ]; then
    cp "$d/hmr4d_results.pt" "$d/1_incam.mp4" "$d/2_global.mp4" "$d/${n}_3_incam_global_horiz.mp4" "$o/" 2>/dev/null
    $PY /content/gvhmr_to_joints.py "$d/hmr4d_results.pt" "$o/joints.npz" --fps "$fps" >> "$o/demo.log" 2>&1
    echo "=== $n 完了 rc=$rc 秒=$((t1-t0))"
  else
    echo "=== $n 失敗 rc=$rc 秒=$((t1-t0))"; tail -5 "$o/demo.log"
  fi
  echo "$n	$fps	$rc	$((t1-t0))" >> /content/out/timing.tsv
done
echo "すべて終わった"
