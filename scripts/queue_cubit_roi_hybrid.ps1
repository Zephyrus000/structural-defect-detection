$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')

$job = '.cache/cubit_seg_roi_512'
$yoloRun = Join-Path $job 'runs/yolo11n_seg_cubit_roi_512_e100'
$launch = Get-Content -Raw -LiteralPath "$job/logs/launch.json" | ConvertFrom-Json
$yolo = Get-Process -Id $launch.pid -ErrorAction SilentlyContinue
if ($null -ne $yolo) {
    $startedAt = ([DateTimeOffset]$launch.started_at).LocalDateTime
    if (($yolo.StartTime - $startedAt).Duration().TotalSeconds -lt 30) {
        Write-Output "Waiting for YOLO11n-seg (PID $($launch.pid)) to finish."
        $yolo.WaitForExit()
    }
}

$latest = Get-Content -LiteralPath "$yoloRun/results.csv" -Tail 1
if (($latest -split ',')[0] -ne '100' -or
    -not (Test-Path -LiteralPath "$yoloRun/weights/best.pt" -PathType Leaf) -or
    -not (Test-Path -LiteralPath "$yoloRun/weights/last.pt" -PathType Leaf) -or
    -not (Select-String -LiteralPath "$job/logs/stdout.log" -SimpleMatch '100 epochs completed' -Quiet)) {
    throw 'YOLO11n-seg did not finish 100 epochs and finalize its checkpoints.'
}

Write-Output 'YOLO11n-seg finished. Starting Hybrid efficient teacher.'
& .\.venv\Scripts\sdd.exe train --config configs/experiments/cubit_hybrid_roi_512_e100.yaml --run-id hybrid_roi_efficient_512_e100
exit $LASTEXITCODE
