# Flash one board of the voice demo. Finds its USB port by itself.
#   powershell -ExecutionPolicy Bypass -File flash.ps1 s3
#   powershell -ExecutionPolicy Bypass -File flash.ps1 wroom
param([Parameter(Mandatory)][ValidateSet('s3', 'wroom')][string]$Board, [string]$Port)
$vid = if ($Board -eq 's3') { 'VID_303A' } else { 'VID_(10C4|1A86|0403)' }
$chip = if ($Board -eq 's3') { 'esp32s3' } else { 'esp32' }
$bin = Join-Path $PSScriptRoot "bin\$Board.bin"
if (-not $Port) {
    $found = @(Get-CimInstance Win32_PnPEntity | Where-Object { $_.PNPDeviceID -match $vid -and $_.Name -match '\((COM\d+)\)' })
    if ($found.Count -ne 1) {
        Write-Host "Found $($found.Count) matching boards. Plug in exactly one $Board board with a DATA cable, or add: -Port COMx"
        exit 1
    }
    $Port = [regex]::Match($found[0].Name, '\((COM\d+)\)').Groups[1].Value
}
$tool = Get-ChildItem "$env:LOCALAPPDATA\Arduino15\packages\esp32\tools\esptool_py" -Recurse -Filter esptool.exe | Select-Object -First 1
Write-Host "Flashing $Board on $Port"
& $tool.FullName --chip $chip --port $Port --baud 460800 write-flash 0x0 $bin
exit $LASTEXITCODE
