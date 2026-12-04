$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')

$job = '.cache/cubit_seg_roi_512'
$queue = Get-Content -Raw -LiteralPath "$job/logs/hybrid_queue.json" | ConvertFrom-Json
$hybrid = Get-Process -Id $queue.pid -ErrorAction SilentlyContinue
if ($null -ne $hybrid) {
    $startedAt = ([DateTimeOffset]$queue.started_at).LocalDateTime
    if (($hybrid.StartTime - $startedAt).Duration().TotalSeconds -lt 30) {
        Write-Output "Waiting for the Hybrid teacher queue (PID $($queue.pid)) to finish."
        $hybrid.WaitForExit()
    }
}

$python = '.\.venv\Scripts\python.exe'
& $python -u scripts/select_cubit_roi_teachers.py
if ($LASTEXITCODE -ne 0) { throw 'Teacher selection failed.' }

$config = "$job/selected_multi_teacher_roi.yaml"
$cacheIndex = & $python -c "from pathlib import Path; from structural_defect_detection.config import ConfigLoader; import sys; print(Path(ConfigLoader.load(sys.argv[1]).training.distillation.yolo.cache_dir) / 'index.json')" $config
if ($LASTEXITCODE -ne 0) { throw 'Selected KD config could not be loaded.' }
if (-not (Test-Path -LiteralPath $cacheIndex -PathType Leaf)) {
    & $python -u scripts/cache_yolo_teacher.py --config $config --device 0 --batch 8
    if ($LASTEXITCODE -ne 0) { throw 'YOLO ROI cache generation failed.' }
}

$selected = Get-Content -Raw -LiteralPath "$job/teacher_roi_selection.json" | ConvertFrom-Json
$hybridHash = (Get-FileHash -LiteralPath $selected.selected.hybrid.checkpoint -Algorithm SHA256).Hash.ToLowerInvariant()
if ($hybridHash -ne $selected.selected.hybrid.sha256) { throw 'Selected Hybrid weights changed before KD.' }

Write-Output 'Both teachers selected. Starting multi-teacher KD.'
& .\.venv\Scripts\sdd.exe train --config $config --run-id cnn_depthwise_roi_multi_teacher
exit $LASTEXITCODE
