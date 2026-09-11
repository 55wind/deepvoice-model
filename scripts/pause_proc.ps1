# 다른 프로젝트 작업을 **죽이지 않고** 멈춘다.
#
# 왜 필요한가 (2026-09-02)
#   3080 한 장을 BlackBox 와 나눠 쓴다. 그런데 충돌은 GPU 가 아니라 CPU 에서 났다 —
#   BlackBox 의 make_submit.py 는 CUDA_VISIBLE_DEVICES=-1 로 CPU 전용이고
#   OMP_NUM_THREADS=5 를 잡는다. 물리 8코어에서 우리가 4를 더 쓰면 과구독이라
#   GPU 를 먹여줄 CPU 가 없어 추출이 한 시간 동안 한 샤드도 못 나갔다.
#
#   Stop-Process 는 그쪽 진행분을 날린다. NtSuspendProcess 로 얼려두면 메모리와
#   진행 상태가 그대로 남아 Resume 하는 순간 이어서 돈다.
#
#   .\scripts\pause_proc.ps1 -Pids 6044,16412
#   .\scripts\pause_proc.ps1 -Pids 6044,16412 -Resume
param(
    [Parameter(Mandatory = $true)][int[]]$Pids,
    [switch]$Resume
)

$sig = @'
using System;
using System.Runtime.InteropServices;
public static class NtProc {
    [DllImport("ntdll.dll", SetLastError = true)]
    public static extern int NtSuspendProcess(IntPtr handle);
    [DllImport("ntdll.dll", SetLastError = true)]
    public static extern int NtResumeProcess(IntPtr handle);
}
'@
if (-not ('NtProc' -as [type])) { Add-Type -TypeDefinition $sig }

foreach ($procId in $Pids) {
    $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
    if (-not $p) { "PID $procId : 없음"; continue }
    try {
        if ($Resume) {
            [void][NtProc]::NtResumeProcess($p.Handle)
            "PID $procId ($($p.ProcessName)) : 재개"
        } else {
            [void][NtProc]::NtSuspendProcess($p.Handle)
            "PID $procId ($($p.ProcessName)) : 일시정지"
        }
    } catch {
        "PID $procId : 실패 - $($_.Exception.Message)"
    }
}
