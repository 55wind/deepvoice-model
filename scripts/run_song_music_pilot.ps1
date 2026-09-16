# Continue only after the already-running train cache has released the GPU.
# The cache command is resumable, so an interrupted first stage can simply be
# restarted before invoking this orchestrator again.
param(
    [int]$WaitForPid = 0
)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$py = (Resolve-Path '.\.venv\Scripts\python.exe').Path
if ($WaitForPid -gt 0) {
    Wait-Process -Id $WaitForPid
}

& $py scripts\cache_music_stems.py --split val --tag song_music_pilot --datasets sonics-fv,fma-rv,aihub-kpop-loop,aihub-gugak-score-audio --per-dataset 100
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $py scripts\train_music_stems.py --tag song_music_pilot --epochs 40 --out music_song_stem_pilot.pt
exit $LASTEXITCODE
