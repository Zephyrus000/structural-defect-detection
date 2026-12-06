<#
.SYNOPSIS
Select ROI teachers, build their cache, and start multi-teacher distillation.
#>
param(
    [string]$Job = '.cache/cubit_seg_roi_512',
    [string]$YoloRun = 'yolo11n_seg_cubit_roi_512_e100',
    [string]$HybridRun = 'hybrid_roi_efficient_512_e100',
    [string]$BaseConfig = 'configs/experiments/cubit_cnn_depthwise_roi_multi_teacher_kd.yaml',
    [string]$StudentRunId = 'cnn_depthwise_roi_multi_teacher',
    [string]$Device = 'cuda:0',
    [int]$Epochs = 100,
    [int]$Batch = 8,
    [string]$Python = '.venv/Scripts/python.exe'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')

$queue = Get-Content -Raw -LiteralPath "$job/logs/hybrid_queue.json" | ConvertFrom-Json
$hybrid = Get-Process -Id $queue.pid -ErrorAction SilentlyContinue
if ($null -ne $hybrid) {
    $startedAt = ([DateTimeOffset]$queue.started_at).LocalDateTime
    if (($hybrid.StartTime - $startedAt).Duration().TotalSeconds -lt 30) {
        Write-Output "Waiting for the Hybrid teacher queue (PID $($queue.pid)) to finish."
        $hybrid.WaitForExit()
    }
}

& $Python -u scripts/select_cubit_roi_teachers.py --job $Job --epochs $Epochs --device $Device --yolo-run $YoloRun --hybrid-run $HybridRun --base-config $BaseConfig
if ($LASTEXITCODE -ne 0) { throw 'Teacher selection failed.' }

$config = "$job/selected_multi_teacher_roi.yaml"
$cacheIndex = & $python -c "from pathlib import Path; from structural_defect_detection.config import ConfigLoader; import sys; print(Path(ConfigLoader.load(sys.argv[1]).training.distillation.yolo.cache_dir) / 'index.json')" $config
if ($LASTEXITCODE -ne 0) { throw 'Selected KD config could not be loaded.' }
if (-not (Test-Path -LiteralPath $cacheIndex -PathType Leaf)) {
    & $Python -u scripts/cache_yolo_teacher.py --config $config --device $Device --batch $Batch
    if ($LASTEXITCODE -ne 0) { throw 'YOLO ROI cache generation failed.' }
}

$selected = Get-Content -Raw -LiteralPath "$job/teacher_roi_selection.json" | ConvertFrom-Json
$hybridHash = (Get-FileHash -LiteralPath $selected.selected.hybrid.checkpoint -Algorithm SHA256).Hash.ToLowerInvariant()
if ($hybridHash -ne $selected.selected.hybrid.sha256) { throw 'Selected Hybrid weights changed before KD.' }

Write-Output 'Both teachers selected. Starting multi-teacher KD.'
& $Python -m structural_defect_detection train --config $config --run-id $StudentRunId
exit $LASTEXITCODE
