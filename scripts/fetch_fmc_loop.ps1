$dest = "D:\ORCA\Deepvoice_Model\data\external\raw\fakemusiccaps\FakeMusicCaps.zip"
$url  = "https://zenodo.org/records/15063698/files/FakeMusicCaps.zip?download=1"
$curl = "C:\Program Files\Git\mingw64\bin\curl.exe"
$log  = "D:\ORCA\Deepvoice_Model\logs_fetch_fmc.log"
# curl 내부 --retry 는 윈도우에서 -C - 와 충돌해 "Failed seeking to end of file"
# 로 헛돈다(2026-09-11 실측, 48분 정지). 그래서 curl 을 매번 **새로** 띄운다.
# 새 프로세스는 파일 크기를 다시 읽어 정확히 이어받는다.
for ($i = 1; $i -le 500; $i++) {
    $before = if (Test-Path $dest) { (Get-Item $dest).Length } else { 0 }
    "[{0}] 시도 {1}  현재 {2:N2} GB" -f (Get-Date -Format HH:mm:ss), $i, ($before/1GB) |
        Out-File -FilePath $log -Append -Encoding utf8
    & $curl -L -C - --connect-timeout 30 --speed-time 120 --speed-limit 1024 `
            --no-progress-meter -o $dest $url 2>> $log
    if ($LASTEXITCODE -eq 0) {
        "[{0}] 완료 {1:N2} GB" -f (Get-Date -Format HH:mm:ss), ((Get-Item $dest).Length/1GB) |
            Out-File -FilePath $log -Append -Encoding utf8
        break
    }
    Start-Sleep -Seconds 10
}
