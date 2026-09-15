# 음악 헤드 v4: Suno 추출 완료 대기 -> 목록 -> 캐시(묶음마다 GPU 확인) -> 학습
Set-Location D:\ORCA\Deepvoice_Model
$py = ".\.venv\Scripts\python.exe"
function Wait-GpuFree {
    $ok = 0
    while ($ok -lt 3) {
        $n = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'BlackBox_Model' }).Count
        $m = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits).Trim()
        if ($n -eq 0 -and $m -lt 2800) { $ok++ } else { $ok = 0 }
        if ($ok -lt 3) { Start-Sleep -Seconds 20 }
    }
}
while (-not (Select-String -Path logs_extract_suno.log -Pattern '^완료' -Quiet -Encoding UTF8)) { Start-Sleep -Seconds 30 }
"{0} extraction done" -f (Get-Date -Format HH:mm:ss)
& $py -u scripts\build_music_v4_items.py 2>&1 | Out-File -Encoding utf8 logs_v4_items.log
foreach ($name in @("val_bgm", "val_suno", "train_suno", "train_mix")) {
    while ($true) {
        Wait-GpuFree
        $out = & $py -u scripts\cache_music_items.py --items "data\external\feats\items_v4_$name.json" --tag "v4_$name" --max-items 400 2>&1 | ForEach-Object { "$_" }
        $code = $LASTEXITCODE
        "{0} [{1}] {2}" -f (Get-Date -Format HH:mm:ss), $name, ($out | Select-Object -Last 1)
        if ($code -ne 0) { "stop: $name exit $code"; exit 1 }
        if (($out | Select-Object -Last 1) -match '^complete') { break }
    }
}
"{0} train start" -f (Get-Date -Format HH:mm:ss)
& $py -u scripts\train_music_v4.py --out music_v4.pt 2>&1 | Out-File -Encoding utf8 logs_train_v4.log
& $py -u scripts\train_music_v4.py --no-mix --out music_v4_nomix.pt 2>&1 | Out-File -Encoding utf8 logs_train_v4_nomix.log
"{0} all done" -f (Get-Date -Format HH:mm:ss)
