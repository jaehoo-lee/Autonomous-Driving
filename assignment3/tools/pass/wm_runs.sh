#!/bin/bash
# 사용: wm_runs.sh <name> "<--set ...>"  : 6맵 0~40초 dbg_video 로그를 만들고 wm_eval 결과를 출력
cd "$(dirname "$0")/../.."
PY="../../aiad/assignment1/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
NAME=$1; SETS=$2
for s in 7000019 7000024 7000035 7000012 7000002 7000046; do
  "$PY" tools/pass/dbg_video.py $s --t0 0 --t1 40 --every 2 $SETS --name wm_$NAME > /dev/null 2>&1 &
done
wait
"$PY" tools/pass/wm_eval.py data/pass/vid_*_0-40_wm_$NAME.jsonl
