param(
    [Parameter(Mandatory = $true)]
    [int]$WaitForPid
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$py = (Resolve-Path '.\.venv\Scripts\python.exe').Path

# Held-out Udio and the three held-out human-music domains stay untouched
# until all Suno/FMA/K-pop/MUSAN train embeddings have been cached.
Wait-Process -Id $WaitForPid
& $py scripts\cache_music_stems.py --split val --tag song_music_full --datasets sonics-fv,fma-rv,aihub-kpop-loop,aihub-gugak-score-audio --per-dataset 300
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $py scripts\train_music_stems.py --tag song_music_full --epochs 50 --out music_song_stem_full.pt
exit $LASTEXITCODE
