# Bat log serial cua camera_test trong N giay va luu vao logs/. Khong reset chip neu -NoReset.
#   & .\capture.ps1 -Port COM3 -Seconds 60 -Name lan1 [-NoReset]
param([string]$Port = "COM3", [int]$Seconds = 60, [string]$Name = "run", [switch]$NoReset)
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs | Out-Null
$p = New-Object System.IO.Ports.SerialPort $Port, 115200
$p.DtrEnable = $false; $p.RtsEnable = $false; $p.Open()
if (-not $NoReset) { $p.RtsEnable = $true; Start-Sleep -Milliseconds 150; $p.RtsEnable = $false }
$end = (Get-Date).AddSeconds($Seconds); $sb = ''
while ((Get-Date) -lt $end) { $sb += $p.ReadExisting(); Start-Sleep -Milliseconds 200 }
$sb += $p.ReadExisting(); $p.Close()
$out = "logs/$Name.log"
Set-Content -Path $out -Value $sb -Encoding utf8
"da luu $out"
