<#
.SYNOPSIS
Wait for YOLO ROI training and start the configured Hybrid teacher.
#>
param(
    [string]$Job = '.cache/cubit_seg_roi_512',
    [string]$YoloRun = 'yolo11n_seg_cubit_roi_512_e100',
    [string]$HybridConfig = 'configs/experiments/cubit_hybrid_roi_512_e100.yaml',
    [string]$HybridRunId = 'hybrid_roi_efficient_512_e100',
    [int]$Epochs = 100,
    [string]$Python = '.venv/Scripts/python.exe'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')

$yoloDirectory = Join-Path $Job "runs/$YoloRun"
$launch = Get-Content -Raw -LiteralPath "$job/logs/launch.json" | ConvertFrom-Json
$yolo = Get-Process -Id $launch.pid -ErrorAction SilentlyContinue
if ($null -ne $yolo) {
    $startedAt = ([DateTimeOffset]$launch.started_at).LocalDateTime
    if (($yolo.StartTime - $startedAt).Duration().TotalSeconds -lt 30) {
        Write-Output "Waiting for YOLO11n-seg (PID $($launch.pid)) to finish."
        $yolo.WaitForExit()
    }
}

$latest = Get-Content -LiteralPath "$yoloDirectory/results.csv" -Tail 1
if (($latest -split ',')[0].Trim() -ne "$Epochs" -or
    -not (Test-Path -LiteralPath "$yoloDirectory/weights/best.pt" -PathType Leaf) -or
    -not (Test-Path -LiteralPath "$yoloDirectory/weights/last.pt" -PathType Leaf) -or
    -not (Select-String -LiteralPath "$job/logs/stdout.log" -SimpleMatch "$Epochs epochs completed" -Quiet)) {
    throw "YOLO11n-seg did not finish $Epochs epochs and finalize its checkpoints."
}

Write-Output 'YOLO11n-seg finished. Starting Hybrid efficient teacher.'
& $Python -m structural_defect_detection train --config $HybridConfig --run-id $HybridRunId
exit $LASTEXITCODE
