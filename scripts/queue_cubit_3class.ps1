param([switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')

$job = '.cache/cubit_seg_roi_3class'
$logs = Join-Path $job 'logs'
$runs = Join-Path $job 'runs'
$yoloName = 'yolo11n_seg_cubit_3class_roi_512_e100'
$hybridName = 'hybrid_roi_3class_512_e100'
$studentName = 'cnn_depthwise_roi_3class_kd'
$yoloRun = Join-Path $runs $yoloName
$hybridRun = Join-Path $runs $hybridName
$studentRun = Join-Path $runs $studentName
$hybridConfig = 'configs/experiments/cubit_hybrid_3class_roi_512_e100.yaml'
$studentConfig = 'configs/experiments/cubit_cnn_depthwise_3class_roi_multi_teacher_kd.yaml'
$cacheIndex = Join-Path $job 'yolo_roi_cache/index.json'
$python = (Resolve-Path -LiteralPath '.venv/Scripts/python.exe').Path

function Read-JsonFile($Path) {
    Get-Content -Raw -LiteralPath $Path | ConvertFrom-Json
}

function Test-YoloCompleted {
    $results = Join-Path $yoloRun 'results.csv'
    if (-not (Test-Path -LiteralPath $results -PathType Leaf)) { return $false }
    $latest = Get-Content -LiteralPath $results -Tail 1
    return (($latest -split ',')[0].Trim() -eq '100' -and
        (Test-Path -LiteralPath (Join-Path $yoloRun 'weights/best.pt') -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $yoloRun 'weights/last.pt') -PathType Leaf) -and
        (Select-String -LiteralPath (Join-Path $logs 'stdout.log') -SimpleMatch '100 epochs completed' -Quiet))
}

function Get-RecordedYolo($Record) {
    $process = Get-Process -Id $Record.pid -ErrorAction SilentlyContinue
    if ($null -eq $process -or $process.ProcessName -notlike 'python*') { return }
    $start = ([DateTimeOffset]$Record.started_at).LocalDateTime
    if (($process.StartTime - $start).Duration().TotalSeconds -lt 30) { $process }
}

function Set-Phase($Phase, $Detail) {
    $statePath = Join-Path $logs 'queue_3class_state.json'
    $record = [ordered]@{
        pid = $PID
        updated_at = [DateTimeOffset]::Now.ToString('o')
        phase = $Phase
        detail = $Detail
        order = @($yoloName, $hybridName, 'yolo_roi_cache', $studentName)
    }
    $temp = "$statePath.$PID.tmp"
    $record | ConvertTo-Json | Set-Content -LiteralPath $temp -Encoding utf8
    [IO.File]::Move((Convert-Path -LiteralPath $temp), [IO.Path]::GetFullPath($statePath), $true)
    Write-Output "[$($record.updated_at)] $Phase - $Detail"
}

function Confirm-SegmentationRun($Run) {
    $result = Read-JsonFile (Join-Path $Run 'result.json')
    $state = Read-JsonFile (Join-Path $Run 'state.json')
    if ($state.status -ne 'completed' -or $result.status -ne 'completed' -or
        $result.history.Count -ne 100 -or $null -eq $result.best_validation.selection.macro_dice -or
        -not (Test-Path -LiteralPath (Join-Path $Run 'checkpoints/best.pt') -PathType Leaf) -or
        -not (Test-Path -LiteralPath (Join-Path $Run 'checkpoints/last.pt') -PathType Leaf)) {
        throw "The three-class run is incomplete. Inspect $Run."
    }
}

function Invoke-Training($Config, $Name, $Run) {
    if (-not (Test-Path -LiteralPath $Run)) {
        & $python -u -m structural_defect_detection train --config $Config --run-id $Name
        if ($LASTEXITCODE -ne 0) { throw "$Name failed with exit code $LASTEXITCODE." }
    }
    Confirm-SegmentationRun $Run
}

$launchRecord = Read-JsonFile (Join-Path $logs 'launch.json')
if ($launchRecord.run_name -ne $yoloName -or $launchRecord.epochs -ne 100) {
    throw 'The recorded launch does not match the three-class YOLO run.'
}
foreach ($required in @($hybridConfig, $studentConfig, 'scripts/cache_yolo_teacher.py')) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) { throw "Missing $required." }
}
$yoloProcess = Get-RecordedYolo $launchRecord
if ($null -eq $yoloProcess -and -not (Test-YoloCompleted)) {
    throw 'The recorded YOLO process is absent and its completed artifacts are missing.'
}
if ($CheckOnly) {
    [pscustomobject]@{
        yolo_pid = $launchRecord.pid
        yolo_process_alive = ($null -ne $yoloProcess)
        yolo_completed = (Test-YoloCompleted)
        hybrid_exists = (Test-Path -LiteralPath $hybridRun)
        student_exists = (Test-Path -LiteralPath $studentRun)
        cache_exists = (Test-Path -LiteralPath $cacheIndex)
    } | ConvertTo-Json
    return
}

$lockPath = Join-Path $logs 'queue_3class.lock'
$lock = [IO.File]::Open([IO.Path]::GetFullPath($lockPath), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    if ($null -ne $yoloProcess) {
        Set-Phase 'waiting_for_yolo' "Waiting for YOLO PID $($launchRecord.pid) to finish."
        $yoloProcess.WaitForExit()
    }
    if (-not (Test-YoloCompleted)) {
        throw 'YOLO stopped before finishing all epochs and writing both checkpoints.'
    }

    Set-Phase 'training_hybrid' "Run $hybridName."
    Invoke-Training $hybridConfig $hybridName $hybridRun

    Set-Phase 'caching_yolo_teacher' 'Cache YOLO scores for the student train split.'
    if (-not (Test-Path -LiteralPath $cacheIndex -PathType Leaf)) {
        $env:YOLO_CONFIG_DIR = (Resolve-Path -LiteralPath (Join-Path $job 'ultralytics')).Path
        $env:YOLO_AUTOINSTALL = 'false'
        $cacheCommand = "import runpy, site, sys; [site.addsitedir(p) for p in ('.cache/cubit-yolo11n-teacher/env/Lib/site-packages', '.cache/segmentation-roi-selection/cubit_roi_pilot/train-deps', '.cache/cubit-det-tools')]; sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')"
        & $python -u -c $cacheCommand scripts/cache_yolo_teacher.py --config $studentConfig --device 0 --batch 8
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $cacheIndex -PathType Leaf)) {
            throw "YOLO score caching failed with exit code $LASTEXITCODE."
        }
    }

    Set-Phase 'training_student' "Run $studentName with both teachers."
    Invoke-Training $studentConfig $studentName $studentRun
    Set-Phase 'completed' 'Hybrid and multi-teacher CNN student both completed 100 epochs.'
} catch {
    Set-Phase 'failed' $_.Exception.Message
    throw
} finally {
    $lock.Dispose()
}
