# 음악 반주 헤드 v2 — 300개 묶음마다 GPU 가 비었는지 확인하고 돌린다.
#
# 왜 묶음인가 (2026-09-14)
#   이틀간 Kernel-Power 41(비정상 전원 차단) 일곱 번, GPU 소실 네 번.
#   BlackBox 가 GPU 로 학습 중일 때 겹치면 전원이 나가고 두 프로젝트가 같이 죽는다.
#   묶음 사이마다 BlackBox python 이 없고 GPU 메모리가 비었는지 1분 확인한다.
#   CUDA 오류가 나면 캐시가 종료 코드 1 로 끝나고, 여기서 전부 멈춘다(재시도 안 함).
Set-Location D:\ORCA\Deepvoice_Model
$py = ".\.venv\Scripts\python.exe"
$tag = "song_music_v2"
$trainCounts = "sonics-fv=800,fmc-audioldm2=200,fmc-musicgen=200,fmc-musicldm=200,fma-rm=400,aihub-kpop-loop=400,musan-rm=200"
$valCounts   = "sonics-fv=300,fmc-mustango=100,fmc-stableaudio=100,fma-rv=300,aihub-kpop-loop=150,aihub-gugak-score-audio=150"

function Wait-GpuFree {
    $ok = 0
    while ($ok -lt 3) {
        $n = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'BlackBox_Model' }).Count
        $m = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits).Trim()
        if ($n -eq 0 -and $m -lt 2500) { $ok++ } else { $ok = 0 }
        "{0} 대기 blackbox={1} gpu={2}MiB ok={3}/3" -f (Get-Date -Format HH:mm:ss), $n, $m, $ok
        if ($ok -lt 3) { Start-Sleep -Seconds 20 }
    }
}

foreach ($split in @("train", "val")) {
    $counts = if ($split -eq "train") { $trainCounts } else { $valCounts }
    $marker = "data\external\feats\mert_${tag}_$split\done.npy"
    while ($true) {
        Wait-GpuFree
        "{0} {1} 묶음 시작" -f (Get-Date -Format HH:mm:ss), $split
        & $py -u scripts\cache_music_stems.py --split $split --tag $tag --counts $counts --crop-sec 12 --max-items 300
        if ($LASTEXITCODE -ne 0) { "중단: $split 캐시 종료 코드 $LASTEXITCODE (CUDA 오류일 수 있다)"; exit 1 }
        $left = & $py -c "import numpy as np; print(int((np.load(r'$marker')==0).sum()))"
        "{0} {1} 남은 {2}" -f (Get-Date -Format HH:mm:ss), $split, $left
        if ([int]$left -eq 0) { break }
    }
}
"{0} 학습 시작" -f (Get-Date -Format HH:mm:ss)
& $py -u scripts\train_music_stems.py --tag $tag --epochs 50 --out music_song_stem_v2.pt
"학습 종료 코드 $LASTEXITCODE"
