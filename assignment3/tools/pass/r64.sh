#!/bin/sh
# usage: tools/pass/r64.sh NAME "extra --set flags"   (p17 base, 64 maps, prints summary)
n=$1; shift
B="--set ODO_FIX=1 --set ODO_GAIN=0.8 --set PARTIAL_SHIFT=1 --set LOST_REACT=2 --set LOST_REACT_GRASS=0.3 --set PARTIAL_EDGE=1 --set MARK_CENTER=1 --set MARK_W=0.5 --set MARK_GATE=0.4 --set SCAN_GATE_LOST_OPEN=1 --set OFFROAD_DROP=1"
P17="$B --set PLANNER2=1 --set P2_SPLIT=1 --set P2_RACE=0.5 --set P2_CURVE_EDGE=0.4 --set PP_SAG=0.2 --set WM_PRIOR=1 --set WM_BULGE=1 --set P2_HOLD_SIDE=1 --set WM_KF=1 --set WM_LANE_UNLOCK=4 --set KF_ROAD_CLAMP=0.4 --set P2_ALONG_HOLD=1 --set P2_PASSES=1 --set P2_STITCH=1 --set ROAD_FLIP_GUARD=0.03 --set SCAN_SINGLE_NORMAL=1 --set WM_NEW_MAX=20 --set P2_DEBOUNCE=4 --set P2_DEBOUNCE_ROAD=1 --set ROAD_END_TRIM=0.03 --set P2_A_CURVE=45 --set ONPATH_CREEP_V=0.7 --set P2_BLIND=1 --set P2_BLIND_OUTER=20 --set SIG_LAUNCH=1 --set SIG_RETRO=1 --set SIG_MARGIN=0.06 --set SIG_ACCEL=46 --set P2_CURVE_ROAD_ONLY=0.5"
export PYTHONIOENCODING=utf-8
S1=${SEEDS1:-$(seq 7000000 7000031 | tr '\n' ' ')}
S2=${SEEDS2:-$(seq 7000032 7000063 | tr '\n' ' ')}
rm -f data/pass/logs/${n}a.txt data/pass/logs/${n}b.txt
(tools/pass/runs.sh ${n}a "$S1" "$P17 $*" &)
(tools/pass/runs.sh ${n}b "$S2" "$P17 $*" &)
sleep 5
until [ -s data/pass/logs/${n}a.txt ] && [ -s data/pass/logs/${n}b.txt ]; do sleep 15; done
echo "== $n : $*"
grep -h 완주 data/pass/logs/${n}?.txt | cut -c1-100
../../aiad/assignment1/.venv/Scripts/python.exe tools/pass/lapstats.py ${n}a ${n}b 2>&1 | tail -1
echo grass $(grep -h grass_timeout data/pass/logs/${n}?.full | awk '{print $1}' | tr '\n' ' ')
