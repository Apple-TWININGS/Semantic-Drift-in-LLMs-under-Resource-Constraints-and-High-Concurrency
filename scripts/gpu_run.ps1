param(
    [Parameter(Mandatory = $true)][string]$HostName,
    [Parameter(Mandatory = $true)][int]$Port,
    [string]$User = "root",
    [string]$Key = "$env:USERPROFILE\.ssh\id_ed25519_gpu"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$bundle = Join-Path $env:TEMP "driftlab.gpu.bundle"

Write-Host "== 1/4 打包仓库 =="
Push-Location $repo
git bundle create $bundle --all | Out-Null
Pop-Location

Write-Host "== 2/4 上传 bundle + runner =="
$remote = "/root/gpu_driftlab"
ssh -i $Key -p $Port -o BatchMode=yes -o StrictHostKeyChecking=accept-new "$User@$HostName" "mkdir -p $remote"
scp -i $Key -P $Port -o BatchMode=yes $bundle "$User@${HostName}:$remote/repo.bundle"
scp -i $Key -P $Port -o BatchMode=yes (Join-Path $PSScriptRoot "gpu_remote.sh") "$User@${HostName}:$remote/gpu_remote.sh"

Write-Host "== 3/4 远端执行 =="
ssh -i $Key -p $Port -o BatchMode=yes "$User@$HostName" "bash /root/gpu_driftlab/gpu_remote.sh"

Write-Host "== 4/4 拉回结果 =="
$outDir = Join-Path $repo "results\gpu"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
scp -i $Key -P $Port -o BatchMode=yes "$User@${HostName}:/root/gpu_driftlab/repo/results/gpu/*.json" $outDir

Write-Host "完成 → $outDir"
