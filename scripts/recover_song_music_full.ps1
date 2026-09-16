param()

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$py = (Resolve-Path '.\.venv\Scripts\python.exe').Path

function Wait-GpuClear {
    # Do not contend with the separate BlackBox run.  Require a full minute of
    # both low GPU allocation and no BlackBox Python process before caching.
    $ok = 0
    while ($ok -lt 3) {
        $blackbox = @(Get-CimInstance Win32_Process | Where-Object {
            $_.Name -match 'python' -and $_.CommandLine -match 'BlackBox_Model'
        }).Count
        $mem = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits).Trim()
        if ($blackbox -eq 0 -and $mem -lt 2500) { $ok++ } else { $ok = 0 }
        "{0} blackbox={1} gpu={2}MiB stable={3}/3" -f (Get-Date -Format HH:mm:ss), $blackbox, $mem, $ok
        if ($ok -lt 3) { Start-Sleep -Seconds 20 }
    }
}

function Run-Cache([string[]]$Args) {
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        Wait-GpuClear
        & $py @Args
        if ($LASTEXITCODE -eq 0) { return }
        "cache attempt $attempt failed; successful rows are saved. Retrying after GPU clears."
        Start-Sleep -Seconds 30
    }
    throw 'cache failed three times'
}

Run-Cache @('scripts\cache_music_stems.py', '--split', 'train', '--tag', 'song_music_full',
            '--datasets', 'sonics-fv,fma-rm,aihub-kpop-loop,musan-rm', '--per-dataset', '1934', '--retry-zero')
Run-Cache @('scripts\cache_music_stems.py', '--split', 'val', '--tag', 'song_music_full',
            '--datasets', 'sonics-fv,fma-rv,aihub-kpop-loop,aihub-gugak-score-audio', '--per-dataset', '300', '--retry-zero')
Wait-GpuClear
& $py scripts\train_music_stems.py --tag song_music_full --epochs 50 --out music_song_stem_full.pt
exit $LASTEXITCODE
