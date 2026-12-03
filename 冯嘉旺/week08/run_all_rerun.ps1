# 全量重跑脚本（LCQMC）
# 目的：把 3 个训练 + 3 个评测按验收配置重跑一遍，产出学生可复看的日志三件套。
# 说明：每个 python 进程自己会把 stdout/stderr tee 到 outputs/lcqmc/logs/<method>_console.log，
#       这里只在 master log 里记"第几步、开始/结束时间、退出码"，方便事后核对总耗时。
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$env:PYTHONUNBUFFERED = "1"
$master = Join-Path $root "outputs\lcqmc\logs\_full_rerun_master.log"

New-Item -ItemType Directory -Path (Split-Path -Parent $master) -Force | Out-Null

function Log($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $master -Value $line -Encoding UTF8
    Write-Output $line
}

$steps = @(
    @{ name = "1_biencoder_cosine";  cmd = @("biencoder/train.py",    "--loss", "cosine",  "--epochs", "3", "--num_hidden_layers", "4", "--batch_size", "32", "--seed", "42", "--log_every", "50") },
    @{ name = "2_biencoder_triplet"; cmd = @("biencoder/train.py",    "--loss", "triplet", "--epochs", "3", "--num_hidden_layers", "4", "--batch_size", "32", "--seed", "42", "--log_every", "50") },
    @{ name = "3_crossencoder";      cmd = @("crossencoder/train.py",  "--epochs", "3", "--num_hidden_layers", "4", "--batch_size", "32", "--seed", "42", "--log_every", "50") },
    @{ name = "4_eval_biencoder_cosine";  cmd = @("biencoder/evaluate.py",   "--ckpt", "outputs/lcqmc/checkpoints/biencoder_cosine_best.pt") },
    @{ name = "5_eval_biencoder_triplet"; cmd = @("biencoder/evaluate.py",   "--ckpt", "outputs/lcqmc/checkpoints/biencoder_triplet_best.pt") },
    @{ name = "6_eval_crossencoder";      cmd = @("crossencoder/evaluate.py", "--ckpt", "outputs/lcqmc/checkpoints/crossencoder_best.pt") }
)

Log "================ 全量重跑开始（共 $($steps.Count) 步）================"
foreach ($s in $steps) {
    $t0 = Get-Date
    Log "▶ 开始 $($s.name) : python $($s.cmd -join ' ')"
    & python @($s.cmd)
    $code = $LASTEXITCODE
    $dt = [int]((Get-Date) - $t0).TotalSeconds
    Log "■ 结束 $($s.name) : exit=$code  用时 ${dt}s"
    if ($code -ne 0) { exit $code }
}
Log "================ 全部步骤成功 ================"
