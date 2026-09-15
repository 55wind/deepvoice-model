# BlackBox 가 GPU 를 놓으면: LL 음악 프로브 검증 -> 전화채널 음성 시험.
Set-Location D:\ORCA\Deepvoice_Model
$py = ".\.venv\Scripts\python.exe"
$ok = 0
while ($ok -lt 3) {
    $n = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'BlackBox_Model' }).Count
    $m = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits).Trim()
    if ($n -eq 0 -and $m -lt 2800) { $ok++ } else { $ok = 0 }
    if ($ok -lt 3) { Start-Sleep -Seconds 30 }
}
"{0} GPU 비었음 — LL 검증 시작" -f (Get-Date -Format HH:mm:ss)
& $py -u scripts\validate_submit.py data\external\packages\submit_LL_music_probe.zip --data submit_hybrid\data *> logs_validate_LL.log
"{0} LL 검증 종료 코드 {1}" -f (Get-Date -Format HH:mm:ss), $LASTEXITCODE
& $py -u scripts\check_tel_voice.py *> logs_tel_voice.log
"{0} 전화채널 시험 종료 코드 {1}" -f (Get-Date -Format HH:mm:ss), $LASTEXITCODE
