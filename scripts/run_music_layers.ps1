# JJ안 검증 -> 반주 스템 저장 -> MERT 층별 임베딩(95M, 330M).
# 묶음마다 BlackBox 가 GPU 를 쓰는지 확인하고, 오류가 나면 그 자리에서 멈춘다.
Set-Location D:\ORCA\Deepvoice_Model
$py = ".\.venv\Scripts\python.exe"

function Wait-GpuFree {
    $ok = 0
    while ($ok -lt 3) {
        $n = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'BlackBox_Model' }).Count
        $m = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits).Trim()
        if ($n -eq 0 -and $m -lt 2800) { $ok++ } else { $ok = 0 }
        if ($ok -lt 3) {
            "{0} 대기 blackbox={1} gpu={2}MiB" -f (Get-Date -Format HH:mm:ss), $n, $m
            Start-Sleep -Seconds 20
        }
    }
}

function Run-Chunks($label, $argList) {
    while ($true) {
        Wait-GpuFree
        "{0} [{1}] 묶음 시작" -f (Get-Date -Format HH:mm:ss), $label
        $out = & $py -u @argList 2>&1 | ForEach-Object { "$_" }
        $code = $LASTEXITCODE
        $out | Select-Object -Last 3 | ForEach-Object { "    $_" }
        if ($code -ne 0) { "[{0}] 중단 — 종료 코드 {1}" -f $label, $code; exit 1 }
        if (($out | Select-Object -Last 1) -match '^complete') { "[{0}] 완료" -f $label; break }
    }
}

Wait-GpuFree
"{0} [JJ 검증] 시작" -f (Get-Date -Format HH:mm:ss)
& $py -u scripts\validate_submit.py data\external\packages\submit_JJ_music_v2.zip --data submit_hybrid\data *> logs_validate_JJ.log
"[JJ 검증] 종료 코드 $LASTEXITCODE"
if ($LASTEXITCODE -ne 0) { "JJ 검증 실패 — 로그 logs_validate_JJ.log"; exit 1 }

Run-Chunks "스템" @("scripts\save_music_stems.py", "--max-items", "400")
Run-Chunks "MERT-95M" @("scripts\embed_music_stems.py", "--model", "95m", "--max-items", "1500")
Run-Chunks "MERT-330M" @("scripts\embed_music_stems.py", "--model", "330m", "--max-items", "1000")
"{0} 전부 완료" -f (Get-Date -Format HH:mm:ss)
