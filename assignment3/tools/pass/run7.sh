#!/bin/bash
# v07 기준 비교: run7.sh 이름 "추가 --set들"
cd "$(dirname "$0")/../.."
PY="/c/Users/ijaeh/Desktop/work/ERICA/3학년 2학기/자율주행/최종팀플/aiad/assignment1/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
"$PY" tools/pass/evalp.py "$1" --workers ${W:-4} ${N:+--n $N} ${B:+--base $B} $2 2>/dev/null > data/pass/logs/$1.full
tail -2 data/pass/logs/$1.full > data/pass/logs/$1.txt
