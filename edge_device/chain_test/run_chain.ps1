# Chay lan luot cac lo anh tren chip: nap du lieu (uploadfs), reset, bat serial, luu log.
# Dung: powershell -File run_chain.ps1 -Port COM4 [-Batches 0,1,2] [-Upload]   (-Upload: nap firmware truoc)
param([string]$Port = "COM4", [int[]]$Batches = @(), [switch]$Upload)
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs | Out-Null
if ($Upload) { pio run -t upload --upload-port $Port | Select-String 'SUCCESS|FAILED' }
if ($Batches.Count -eq 0) { $n = (Get-Content chain_manifest.json -Raw | ConvertFrom-Json).batches.Count; $Batches = 0..($n - 1) }
foreach ($k in $Batches) {
  py prep_chain.py --batch $k
  pio run -t uploadfs --upload-port $Port | Select-String 'SUCCESS|FAILED'
  $p = New-Object System.IO.Ports.SerialPort $Port, 115200
  $p.DtrEnable = $false; $p.RtsEnable = $false; $p.Open()
  $p.RtsEnable = $true; Start-Sleep -Milliseconds 150; $p.RtsEnable = $false
  $end = (Get-Date).AddSeconds(240); $sb = ''
  while ((Get-Date) -lt $end) { $sb += $p.ReadExisting(); if ($sb -match 'CHAIN_DONE|Guru') { Start-Sleep -Milliseconds 800; $sb += $p.ReadExisting(); break }; Start-Sleep -Milliseconds 200 }
  $p.Close()
  Set-Content -Path "logs/chain_batch$k.log" -Value $sb -Encoding utf8
  "lo ${k}: " + ([regex]::Matches($sb, 'CHAIN,').Count) + " dong CHAIN; " + $(if ($sb -match 'CHAIN_DONE') { 'xong' } else { 'KHONG THAY CHAIN_DONE' })
}
