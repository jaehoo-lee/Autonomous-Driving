#!/bin/bash
# usage: sweep_gt.sh out.txt "cfgA" "cfgB" ...   (cfg = space separated KEY=VAL)
PY="/c/Users/ijaeh/Desktop/work/ERICA/3학년 2학기/자율주행/최종팀플/aiad/assignment1/.venv/Scripts/python.exe"
out=$1; shift
for cfg in "$@"; do
  args=""; for x in $cfg; do args="$args --set $x"; done
  for b in 7000000 8000000; do
    "$PY" rl/eval_gt.py --n 128 --base $b $args 2>&1 | tr -d '\0' | grep -a "^cv=" | sed "s/^/$b /" >> $out
  done
done
echo DONE >> $out
