# Zenodo 파일을 구간 병렬로 받는다.
#
# 왜 (2026-09-11 실측)
#   Zenodo 는 CDN 이 없어 CERN 에서 직접 서빙한다. 우리 회선은 Cloudflare 기준
#   27 MB/s 인데 Zenodo 는 연결당 0.22 MB/s 다. 그런데 **연결당** 제한이지
#   IP 당 제한이 아니다 — 8병렬로 각각 0.22 가 그대로 나온다.
#
#     순차   0.22 MB/s
#     8병렬  1.8  MB/s      FakeMusicCaps 12GB 이 8.5시간 -> 56분
#
#   curl 은 `-C -`(이어받기)와 `-r`(구간)을 같이 못 쓰므로, 남은 구간을 작은
#   조각으로 쪼개 받고 크기를 확인한 뒤 이어붙인다. 조각이 실패하면 그것만
#   다시 받고, 완성된 것은 건너뛴다. 재실행이 곧 이어받기다.
#
#   .ps1 은 **UTF-8 BOM** 으로 저장해야 한다. Windows PowerShell 5.1 은 BOM 없는
#   UTF-8 을 ANSI 로 읽어서 한글 주석이 깨지고 파싱이 실패한다.
#
#   사용:
#     powershell -File scripts\fetch_zenodo_parallel.ps1 -Url <URL> -Dest <경로> -Total <바이트>

param(
    [Parameter(Mandatory=$true)][string]$Url,
    [Parameter(Mandatory=$true)][string]$Dest,
    [Parameter(Mandatory=$true)][long]$Total,
    [int]$Chunks = 64,
    [int]$Conc = 8
)

$parts = "$Dest.parts"
$curl  = "C:\Program Files\Git\mingw64\bin\curl.exe"
$log   = "D:\ORCA\Deepvoice_Model\logs_fetch_zenodo.log"

function Say($m) {
    $line = "[{0}] {1}" -f (Get-Date -Format HH:mm:ss), $m
    Write-Output $line
    Add-Content -Path $log -Value $line -Encoding UTF8
}

New-Item -ItemType Directory -Force -Path $parts | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path $Dest) | Out-Null
$have = if (Test-Path $Dest) { (Get-Item $Dest).Length } else { 0L }
if ($have -ge $Total) { Say "이미 완료: $Dest"; exit 0 }

$rem  = $Total - $have
$size = [math]::Ceiling($rem / $Chunks)
Say ("{0}: 받은 {1:N2} GiB, 남은 {2:N2} GiB -> 조각 {3}개 x {4:N0} MiB, 동시 {5}" -f `
     (Split-Path $Dest -Leaf), ($have/1GB), ($rem/1GB), $Chunks, ($size/1MB), $Conc)

$plan = @()
for ($i = 0; $i -lt $Chunks; $i++) {
    $s = $have + ($i * $size)
    if ($s -ge $Total) { break }
    $e = [math]::Min($s + $size - 1, $Total - 1)
    $plan += [pscustomobject]@{
        Index = $i; Start = $s; End = $e; Want = $e - $s + 1
        Path  = Join-Path $parts ("chunk{0:d3}" -f $i)
    }
}

function ChunkDone($c) { (Test-Path $c.Path) -and ((Get-Item $c.Path).Length -eq $c.Want) }

for ($round = 1; $round -le 3; $round++) {
    $todo = @($plan | Where-Object { -not (ChunkDone $_) })
    if ($todo.Count -eq 0) { break }
    Say ("{0}바퀴: 남은 조각 {1}개" -f $round, $todo.Count)
    $running = @{}; $next = 0
    while ($next -lt $todo.Count -or $running.Count -gt 0) {
        while ($running.Count -lt $Conc -and $next -lt $todo.Count) {
            $c = $todo[$next]; $next++
            if (ChunkDone $c) { continue }
            Remove-Item $c.Path -Force -EA SilentlyContinue
            $a = @("-L","--connect-timeout","30","--retry","20","--retry-delay","8",
                   "--retry-all-errors","--no-progress-meter",
                   "-r", ("{0}-{1}" -f $c.Start, $c.End), "-o", $c.Path, $Url)
            $proc = Start-Process -FilePath $curl -ArgumentList $a -WindowStyle Hidden -PassThru
            $running[$proc.Id] = $c
        }
        Start-Sleep -Seconds 5
        foreach ($id in @($running.Keys)) {
            if (-not (Get-Process -Id $id -EA SilentlyContinue)) { $running.Remove($id) }
        }
        $got = (Get-ChildItem $parts -File -EA SilentlyContinue | Measure-Object Length -Sum).Sum
        if ($null -eq $got) { $got = 0 }
        Say ("진행 {0:N2} / {1:N2} GiB ({2:N1}%)  실행 {3}  대기 {4}" -f `
             (($have+$got)/1GB), ($Total/1GB), (($have+$got)/$Total*100),
             $running.Count, ($todo.Count - $next))
    }
}

$bad = @($plan | Where-Object { -not (ChunkDone $_) })
if ($bad.Count -gt 0) { Say ("미완성 조각 {0}개. 다시 실행하면 그것만 받는다." -f $bad.Count); exit 1 }

Say "이어붙이는 중"
$out = [System.IO.File]::Open($Dest, [System.IO.FileMode]::Append, [System.IO.FileAccess]::Write)
try {
    foreach ($c in ($plan | Sort-Object Index)) {
        $in = [System.IO.File]::OpenRead($c.Path)
        try { $in.CopyTo($out, 4MB) } finally { $in.Close() }
    }
} finally { $out.Close() }

$final = (Get-Item $Dest).Length
if ($final -eq $Total) {
    Say ("완료: {0:N2} GiB — 크기 일치" -f ($final/1GB))
    Remove-Item $parts -Recurse -Force
} else {
    Say ("크기 불일치: {0} != {1}. parts 는 남겨 둔다." -f $final, $Total)
    exit 1
}
