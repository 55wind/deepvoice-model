# BlackBox python 이 없고 GPU 메모리가 2.5GB 미만인 상태가 1분 연속이면 캐시를 시작한다.
Set-Location D:\ORCA\Deepvoice_Model
$ok = 0
while ($ok -lt 3) {
    $n = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'BlackBox_Model' -and $_.Name -match 'python' }).Count
    $m = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits).Trim()
    if ($n -eq 0 -and $m -lt 2500) { $ok++ } else { $ok = 0 }
    "{0} blackbox={1} gpu={2}MiB ok={3}" -f (Get-Date -Format HH:mm:ss), $n, $m, $ok
    Start-Sleep -Seconds 20
}
"GPU 비었음 $(Get-Date -Format HH:mm:ss) - 시작"
& .\.venv\Scripts\python.exe -u scripts\cache_voice_pool.py --split val --tag koreal --batch 2 --no-tuned --datasets zeroth-korean,aihub-korean-speech *> logs_koreal_val.log
"캐시 종료 코드 $LASTEXITCODE"
