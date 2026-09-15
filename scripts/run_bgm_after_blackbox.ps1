# BlackBox 가 GPU 를 놓으면 배경음악 겹침 시험을 돌린다.
Set-Location D:\ORCA\Deepvoice_Model
$ok = 0
while ($ok -lt 3) {
    $n = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'BlackBox_Model' }).Count
    $m = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits).Trim()
    if ($n -eq 0 -and $m -lt 2800) { $ok++ } else { $ok = 0 }
    if ($ok -lt 3) { Start-Sleep -Seconds 30 }
}
"{0} GPU free - bgm test start" -f (Get-Date -Format HH:mm:ss)
& .\.venv\Scripts\python.exe -u scripts\check_bgm_music.py 2>&1 | Out-File -Encoding utf8 logs_bgm_music.log
"{0} bgm test exit {1}" -f (Get-Date -Format HH:mm:ss), $LASTEXITCODE
