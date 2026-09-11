# FakeMusicCaps 를 구간 병렬로 받는다.
#
# 왜 (2026-09-11 실측)
#   Zenodo 는 CDN 이 없어 CERN 에서 직접 서빙한다. 우리 회선은 Cloudflare 기준
#   27 MB/s 인데 Zenodo 는 0.22 MB/s 다. 그런데 **연결당** 제한이지 IP 당 제한이
#   아니다 — 3개 병렬로 재보니 각각 0.21~0.22 MB/s 가 그대로 나왔다.
#
#     단일   0.22 MB/s  → 남은 5.4GB 에 8.5시간
#     8병렬  1.7  MB/s  → 약 1시간
#
#   Zenodo 가 206 PARTIAL_CONTENT 를 정확히 돌려주는 것을 확인했다.
#   총 크기 12,889,873,014 bytes.
#
# 설계
#   curl 은 `-C -`(이어받기)와 `-r`(구간)을 **같이 못 쓴다**
#   ("--continue-at is mutually exclusive with --range"). 그래서 이어받기 대신
#   **남은 구간을 작은 조각으로 쪼갠다**. 조각 하나가 실패하면 그 조각만 다시
#   받으면 되고, 이미 완성된 조각은 크기로 판별해 건너뛴다. 재실행해도 안전하다.
#
#   .ps1 은 **UTF-8 BOM** 으로 저장해야 한다. Windows PowerShell 5.1 은 BOM 없는
#   UTF-8 을 ANSI 로 읽어서 한글 주석이 깨지고 파싱이 실패한다(2026-09-11 실측).

$dest   = "D:\ORCA\Deepvoice_Model\data\external\raw\fakemusiccaps\FakeMusicCaps.zip"
$parts  = "D:\ORCA\Deepvoice_Model\data\external\raw\fakemusiccaps\parts"
$url    = "https://zenodo.org/records/15063698/files/FakeMusicCaps.zip?download=1"
$curl   = "C:\Program Files\Git\mingw64\bin\curl.exe"
$log    = "D:\ORCA\Deepvoice_Model\logs_fmc_par.log"
$TOTAL  = 12889873014L
$CHUNKS = 64          # 남은 구간을 몇 조각으로 쪼갤지
$CONC   = 8           # 동시에 돌릴 curl 수

function Say($m) {
    $line = "[{0}] {1}" -f (Get-Date -Format HH:mm:ss), $m
    Write-Output $line
    Add-Content -Path $log -Value $line -Encoding UTF8
}

New-Item -ItemType Directory -Force -Path $parts | Out-Null
$have = if (Test-Path $dest) { (Get-Item $dest).Length } else { 0L }
if ($have -ge $TOTAL) { Say "이미 완료"; exit 0 }

$rem  = $TOTAL - $have
$size = [math]::Ceiling($rem / $CHUNKS)
Say ("시작: 받은 {0:N2} GiB, 남은 {1:N2} GiB → 조각 {2}개 x {3:N0} MiB, 동시 {4}" -f `
     ($have/1GB), ($rem/1GB), $CHUNKS, ($size/1MB), $CONC)

# 조각 목록을 만든다
$plan = @()
for ($i = 0; $i -lt $CHUNKS; $i++) {
    $s = $have + ($i * $size)
    if ($s -ge $TOTAL) { break }
    $e = [math]::Min($s + $size - 1, $TOTAL - 1)
    $plan += [pscustomobject]@{
        Index = $i
        Start = $s
        End   = $e
        Want  = $e - $s + 1
        Path  = Join-Path $parts ("chunk{0:d3}" -f $i)
    }
}

function ChunkDone($c) {
    (Test-Path $c.Path) -and ((Get-Item $c.Path).Length -eq $c.Want)
}

# 최대 3바퀴 돌며 실패한 조각을 다시 받는다
for ($round = 1; $round -le 3; $round++) {
    $todo = @($plan | Where-Object { -not (ChunkDone $_) })
    if ($todo.Count -eq 0) { break }
    Say ("{0}바퀴: 남은 조각 {1}개" -f $round, $todo.Count)

    $running = @{}
    $next = 0
    while ($next -lt $todo.Count -or $running.Count -gt 0) {
        # 빈 자리를 채운다
        while ($running.Count -lt $CONC -and $next -lt $todo.Count) {
            $c = $todo[$next]; $next++
            if (ChunkDone $c) { continue }
            Remove-Item $c.Path -Force -EA SilentlyContinue
            $a = @("-L","--connect-timeout","30","--retry","20","--retry-delay","8",
                   "--retry-all-errors","--no-progress-meter",
                   "-r", ("{0}-{1}" -f $c.Start, $c.End), "-o", $c.Path, $url)
            $proc = Start-Process -FilePath $curl -ArgumentList $a -WindowStyle Hidden -PassThru
            $running[$proc.Id] = $c
        }
        Start-Sleep -Seconds 5
        # 끝난 것을 걷어낸다
        foreach ($id in @($running.Keys)) {
            if (-not (Get-Process -Id $id -EA SilentlyContinue)) { $running.Remove($id) }
        }
        $got = ($parts | ForEach-Object { (Get-ChildItem $_ -File -EA SilentlyContinue | Measure-Object Length -Sum).Sum })
        if ($null -eq $got) { $got = 0 }
        Say ("진행 {0:N2} / {1:N2} GiB ({2:N1}%)  실행 {3}  대기 {4}" -f `
             (($have+$got)/1GB), ($TOTAL/1GB), (($have+$got)/$TOTAL*100),
             $running.Count, ($todo.Count - $next))
    }
}

$bad = @($plan | Where-Object { -not (ChunkDone $_) })
if ($bad.Count -gt 0) {
    Say ("미완성 조각 {0}개. 이 스크립트를 다시 실행하면 그것만 받는다." -f $bad.Count)
    exit 1
}

Say "이어붙이는 중"
$out = [System.IO.File]::Open($dest, [System.IO.FileMode]::Append, [System.IO.FileAccess]::Write)
try {
    foreach ($c in ($plan | Sort-Object Index)) {
        $in = [System.IO.File]::OpenRead($c.Path)
        try { $in.CopyTo($out, 4MB) } finally { $in.Close() }
    }
} finally { $out.Close() }

$final = (Get-Item $dest).Length
if ($final -eq $TOTAL) {
    Say ("완료: {0:N2} GiB — 크기 일치" -f ($final/1GB))
    Remove-Item $parts -Recurse -Force
} else {
    Say ("크기 불일치: {0} != {1}. parts 는 남겨 둔다." -f $final, $TOTAL)
    exit 1
}
