#!/bin/sh
# usage: tools/pass/dbgset.sh NAME "seeds" extra flags...   (p17 base, full-lap dbg jsonl at 10 fps)
n=$1; seeds=$2; shift 2
B="--set ODO_FIX=1 --set ODO_GAIN=0.8 --set PARTIAL_SHIFT=1 --set LOST_REACT=2 --set LOST_REACT_GRASS=0.3 --set PARTIAL_EDGE=1 --set MARK_CENTER=1 --set MARK_W=0.5 --set MARK_GATE=0.4 --set SCAN_GATE_LOST_OPEN=1 --set OFFROAD_DROP=1"
export P17="$B --set PLANNER2=1 --set P2_SPLIT=1 --set P2_RACE=0.5 --set P2_CURVE_EDGE=0.4 --set PP_SAG=0.2 --set WM_PRIOR=1 --set WM_BULGE=1 --set P2_HOLD_SIDE=1 --set WM_KF=1 --set WM_LANE_UNLOCK=4 --set KF_ROAD_CLAMP=0.4 --set P2_ALONG_HOLD=1 --set P2_PASSES=1 --set P2_STITCH=1 --set ROAD_FLIP_GUARD=0.03 --set SCAN_SINGLE_NORMAL=1 --set WM_NEW_MAX=20 --set P2_DEBOUNCE=4 --set P2_DEBOUNCE_ROAD=1 --set ROAD_END_TRIM=0.03 --set P2_A_CURVE=45 --set ONPATH_CREEP_V=0.7 --set P2_BLIND=1 --set P2_BLIND_OUTER=20 --set SIG_LAUNCH=1 --set SIG_RETRO=1 --set SIG_MARGIN=0.06 --set SIG_ACCEL=46 --set P2_CURVE_ROAD_ONLY=0.5 $*"
export PYTHONIOENCODING=utf-8 N=$n
echo $seeds | tr ' ' '\n' | xargs -P 7 -I{} sh -c '../../aiad/assignment1/.venv/Scripts/python.exe tools/pass/dbg_video.py {} --t0 0 --t1 300 --every 5 $P17 --name $N > /dev/null 2>&1'
