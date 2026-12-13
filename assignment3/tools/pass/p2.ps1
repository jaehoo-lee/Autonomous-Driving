# PLANNER2 debug video (aerial + driving view)
# usage: .\tools\pass\p2.ps1 [-Seed 7000019] [-T0 0] [-T1 40] [-Mode p19|p18|p17|p16|p15|p14|p14s|p13|p12|p11|p10|p9|p8|p6|p5|p4|p3|p2|B]
#   p19 = p18 + launch model at measured accel 46, margin 0.06 s + half of path d'' ignored in corner speed
#   p18 = p17 + corner limit 45 + signal entry time recomputed from the latest stop line (SIG_RETRO)
#   p17 = p16 + launch before green so the stop line is crossed fast (SIG_LAUNCH)
#   p16 = p15 + assume a car in the never-seen inside lane of sharp curves (P2_BLIND), experimental
#   p15 = p14 + creep at 2.5 km/h behind a vehicle on the path instead of stopping (ONPATH_CREEP_V) (default)
#   p14 = p13 + cut the far road where it bends against the near curve (ROAD_END_TRIM) + corner limit 35
#   p14s = p14 with the old corner limit 20 (safer: 64/64 finished)
#   p13 = p12 + ignore path-bend slowdowns shorter than 4 frames; road-curve slowdowns stay immediate (P2_DEBOUNCE)
#   p12 = p11 + no new vehicle memory from detections farther than 20 m (WM_NEW_MAX)
#   p11 = p10 + road centre from a single visible edge measured across the road (SCAN_SINGLE_NORMAL)
#   p10 = p9 + reject road fits whose curve ahead flips direction in hairpins (ROAD_FLIP_GUARD)
#   p9 = p8 + continue last frame's path (P2_STITCH)
#   p8 = p6 + no sideways jump next to a car, no tilt margin
#   p6 = p5 + Kalman filter tracking (WM_KF)
#   p5 = p4 + world model traffic rules (lane lock, real lengths, duplicate merge, curve bulge)
#   p4 = p3 + softer corner line, curve edge margin, Pure Pursuit sag limit, a_lat 20
#   p3 = corridor planner + split hitbox + racing line, p2 = first corridor planner, B = old planner
param([int]$Seed = 7000019, [double]$T0 = 0, [double]$T1 = 40, [string]$Mode = "p15", [switch]$Base)

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$a3 = Resolve-Path (Join-Path $here "..\..")
$py = Resolve-Path (Join-Path $a3 "..\..\aiad\assignment1\.venv\Scripts\python.exe")
$env:PYTHONIOENCODING = "utf-8"

$sets = @("ODO_FIX=1", "ODO_GAIN=0.8", "PARTIAL_SHIFT=1", "LOST_REACT=2", "LOST_REACT_GRASS=0.3", "PARTIAL_EDGE=1",
          "MARK_CENTER=1", "MARK_W=0.5", "MARK_GATE=0.4", "SCAN_GATE_LOST_OPEN=1", "OFFROAD_DROP=1")
if ($Base) { $Mode = "B" }
$name = $Mode
if ($Mode -eq "p2") { $sets += "PLANNER2=1" }
if ($Mode -eq "p15") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4", "P2_ALONG_HOLD=1", "P2_PASSES=1", "P2_STITCH=1", "ROAD_FLIP_GUARD=0.03", "SCAN_SINGLE_NORMAL=1", "WM_NEW_MAX=20", "P2_DEBOUNCE=4", "P2_DEBOUNCE_ROAD=1", "ROAD_END_TRIM=0.03", "P2_A_CURVE=35", "ONPATH_CREEP_V=0.7") }
if ($Mode -eq "p16") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4", "P2_ALONG_HOLD=1", "P2_PASSES=1", "P2_STITCH=1", "ROAD_FLIP_GUARD=0.03", "SCAN_SINGLE_NORMAL=1", "WM_NEW_MAX=20", "P2_DEBOUNCE=4", "P2_DEBOUNCE_ROAD=1", "ROAD_END_TRIM=0.03", "P2_A_CURVE=35", "ONPATH_CREEP_V=0.7", "P2_BLIND=1", "P2_BLIND_OUTER=20") }
if ($Mode -eq "p17") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4", "P2_ALONG_HOLD=1", "P2_PASSES=1", "P2_STITCH=1", "ROAD_FLIP_GUARD=0.03", "SCAN_SINGLE_NORMAL=1", "WM_NEW_MAX=20", "P2_DEBOUNCE=4", "P2_DEBOUNCE_ROAD=1", "ROAD_END_TRIM=0.03", "P2_A_CURVE=35", "ONPATH_CREEP_V=0.7", "P2_BLIND=1", "P2_BLIND_OUTER=20", "SIG_LAUNCH=1") }
if ($Mode -eq "p18") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4", "P2_ALONG_HOLD=1", "P2_PASSES=1", "P2_STITCH=1", "ROAD_FLIP_GUARD=0.03", "SCAN_SINGLE_NORMAL=1", "WM_NEW_MAX=20", "P2_DEBOUNCE=4", "P2_DEBOUNCE_ROAD=1", "ROAD_END_TRIM=0.03", "P2_A_CURVE=45", "ONPATH_CREEP_V=0.7", "P2_BLIND=1", "P2_BLIND_OUTER=20", "SIG_LAUNCH=1", "SIG_RETRO=1", "SIG_MARGIN=0.15") }
if ($Mode -eq "p19") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4", "P2_ALONG_HOLD=1", "P2_PASSES=1", "P2_STITCH=1", "ROAD_FLIP_GUARD=0.03", "SCAN_SINGLE_NORMAL=1", "WM_NEW_MAX=20", "P2_DEBOUNCE=4", "P2_DEBOUNCE_ROAD=1", "ROAD_END_TRIM=0.03", "P2_A_CURVE=45", "ONPATH_CREEP_V=0.7", "P2_BLIND=1", "P2_BLIND_OUTER=20", "SIG_LAUNCH=1", "SIG_RETRO=1", "SIG_MARGIN=0.06", "SIG_ACCEL=46", "P2_CURVE_ROAD_ONLY=0.5") }
if ($Mode -eq "p14") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4", "P2_ALONG_HOLD=1", "P2_PASSES=1", "P2_STITCH=1", "ROAD_FLIP_GUARD=0.03", "SCAN_SINGLE_NORMAL=1", "WM_NEW_MAX=20", "P2_DEBOUNCE=4", "P2_DEBOUNCE_ROAD=1", "ROAD_END_TRIM=0.03", "P2_A_CURVE=35") }
if ($Mode -eq "p14s") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4", "P2_ALONG_HOLD=1", "P2_PASSES=1", "P2_STITCH=1", "ROAD_FLIP_GUARD=0.03", "SCAN_SINGLE_NORMAL=1", "WM_NEW_MAX=20", "P2_DEBOUNCE=4", "P2_DEBOUNCE_ROAD=1", "ROAD_END_TRIM=0.03", "P2_A_CURVE=20") }
if ($Mode -eq "p13") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "P2_A_CURVE=20", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4", "P2_ALONG_HOLD=1", "P2_PASSES=1", "P2_STITCH=1", "ROAD_FLIP_GUARD=0.03", "SCAN_SINGLE_NORMAL=1", "WM_NEW_MAX=20", "P2_DEBOUNCE=4", "P2_DEBOUNCE_ROAD=1") }
if ($Mode -eq "p12") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "P2_A_CURVE=20", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4", "P2_ALONG_HOLD=1", "P2_PASSES=1", "P2_STITCH=1", "ROAD_FLIP_GUARD=0.03", "SCAN_SINGLE_NORMAL=1", "WM_NEW_MAX=20") }
if ($Mode -eq "p11") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "P2_A_CURVE=20", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4", "P2_ALONG_HOLD=1", "P2_PASSES=1", "P2_STITCH=1", "ROAD_FLIP_GUARD=0.03", "SCAN_SINGLE_NORMAL=1") }
if ($Mode -eq "p10") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "P2_A_CURVE=20", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4", "P2_ALONG_HOLD=1", "P2_PASSES=1", "P2_STITCH=1", "ROAD_FLIP_GUARD=0.03") }
if ($Mode -eq "p9") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "P2_A_CURVE=20", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4", "P2_ALONG_HOLD=1", "P2_PASSES=1", "P2_STITCH=1") }
if ($Mode -eq "p8") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "P2_A_CURVE=20", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4", "P2_ALONG_HOLD=1", "P2_PASSES=1") }
if ($Mode -eq "p6") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "P2_A_CURVE=20", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1", "WM_KF=1", "WM_LANE_UNLOCK=4", "KF_ROAD_CLAMP=0.4") }
if ($Mode -eq "p5") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "P2_A_CURVE=20", "WM_PRIOR=1", "WM_BULGE=1", "P2_HOLD_SIDE=1") }
if ($Mode -eq "p4") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=0.5", "P2_CURVE_EDGE=0.4", "PP_SAG=0.2", "P2_A_CURVE=20") }
if ($Mode -eq "p3") { $sets += @("PLANNER2=1", "P2_SPLIT=1", "P2_RACE=1") }
$args2 = @()
foreach ($s in $sets) { $args2 += "--set"; $args2 += $s }

Push-Location $a3
try {
    & $py tools/pass/dbg_video.py $Seed --t0 $T0 --t1 $T1 @args2 --name $name
    $vid = Join-Path $a3 ("data\pass\vid_{0}_{1}-{2}_{3}.mp4" -f $Seed, $T0, $T1, $name)
    if ((Test-Path $vid) -and -not $env:P2_NOOPEN) { Start-Process $vid }
} finally { Pop-Location }
