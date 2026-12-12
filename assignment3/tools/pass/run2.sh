#!/bin/bash
# 사용: run2.sh 이름 "추가 --set들"  (wm_dec 기준 위에)
cd "$(dirname "$0")/../.."
PY="/c/Users/ijaeh/Desktop/work/ERICA/3학년 2학기/자율주행/최종팀플/aiad/assignment1/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
BASE="--set PIPELINE=v2 --set v2.VD_RANGE=25 --set v2.VD_SPAN=0.4 --set v2.LOW_H=0.8 --set v2.BIG_UNKNOWN_LEN=1 --set v2.DECIDE_T=0.6"
"$PY" tools/pass/evalp.py "$1" --workers ${W:-5} ${N:+--n $N} $BASE $2 2>/dev/null > data/pass/logs/$1.full
tail -2 data/pass/logs/$1.full > data/pass/logs/$1.txt
