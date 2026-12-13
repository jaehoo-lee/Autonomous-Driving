# PLANNER2 debug video (aerial + driving view)
# usage: .\tools\pass\p2.ps1 [-Seed 7000019] [-T0 0] [-T1 40] [-Base]   (-Base = config B for comparison)
param([int]$Seed = 7000019, [double]$T0 = 0, [double]$T1 = 40, [switch]$Base)

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$a3 = Resolve-Path (Join-Path $here "..\..")
$py = Resolve-Path (Join-Path $a3 "..\..\aiad\assignment1\.venv\Scripts\python.exe")
$env:PYTHONIOENCODING = "utf-8"

$sets = @("ODO_FIX=1", "ODO_GAIN=0.8", "PARTIAL_SHIFT=1", "LOST_REACT=2", "LOST_REACT_GRASS=0.3", "PARTIAL_EDGE=1",
          "MARK_CENTER=1", "MARK_W=0.5", "MARK_GATE=0.4", "SCAN_GATE_LOST_OPEN=1", "OFFROAD_DROP=1")
$name = "B"
if (-not $Base) { $sets += "PLANNER2=1"; $name = "p2" }
$args2 = @()
foreach ($s in $sets) { $args2 += "--set"; $args2 += $s }

Push-Location $a3
try {
    & $py tools/pass/dbg_video.py $Seed --t0 $T0 --t1 $T1 @args2 --name $name
    $vid = Join-Path $a3 ("data\pass\vid_{0}_{1}-{2}_{3}.mp4" -f $Seed, $T0, $T1, $name)
    if ((Test-Path $vid) -and -not $env:P2_NOOPEN) { Start-Process $vid }
} finally { Pop-Location }
