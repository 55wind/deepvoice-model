Set-Location D:\ORCA\Deepvoice_Model
$py = ".\.venv\Scripts\python.exe"
foreach ($name in @("train_suno", "train_mix")) {
    while ($true) {
        while ([int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits).Trim() -gt 7000) { Start-Sleep -Seconds 15 }
        $out = & $py -u scripts\cache_music_items.py --items "data\external\feats\items_v4_$name.json" --tag "v4_$name" --max-items 200 2>&1 | ForEach-Object { "$_" }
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