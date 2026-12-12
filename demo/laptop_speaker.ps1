# Plays the demo's sounds on the laptop speaker. It reads the detected words from the board's
# USB port (the S3 prints ">>> on  (91%)", the WROOM prints "heard: on (91%)").
# It beeps and does not say the word: the S3's microphone would hear the word and react again.
#   powershell -ExecutionPolicy Bypass -File laptop_speaker.ps1
#   powershell -ExecutionPolicy Bypass -File laptop_speaker.ps1 -Test     (try the sounds, no board)
#   powershell -ExecutionPolicy Bypass -File laptop_speaker.ps1 -Say on   (WROOM only: act as if "on" was heard)
param([string]$Port, [switch]$Test, [string]$Say, [int]$Seconds = 0)

# word -> list of (frequency Hz, milliseconds)
$sounds = @{
    on = @(, @(1200, 250)); off = @(, @(500, 250)); stop = @(, @(300, 500)); go = @(@(800, 120), @(1200, 200))
    yes = @(@(1200, 120), @(1600, 200)); no = @(@(600, 120), @(400, 200))
    left = @(, @(800, 150)); right = @(, @(1000, 150))
    up = @(@(800, 120), @(1200, 120), @(1800, 180)); down = @(@(1800, 120), @(1200, 120), @(800, 180))
}
function Get-Word([string]$line) {
    if ($line -match '(?:>>>|heard:|typed:)\s+(\w+)' -and $sounds.ContainsKey($Matches[1])) { $Matches[1] }
}
function Invoke-Sound([string]$word) { foreach ($b in $sounds[$word]) { [console]::Beep($b[0], $b[1]) } }

if ($Test) {
    foreach ($line in '>>> on  (91%)', 'heard: up (80%)', 'typed: no', 'mic -40 dBFS hears: yes 90%') {
        $w = Get-Word $line
        "{0,-32} -> {1}" -f $line, $(if ($w) { $w } else { '(no sound)' })
        if ($w) { Invoke-Sound $w }
    }
    exit 0
}
if (-not $Port) {
    $found = @(Get-CimInstance Win32_PnPEntity | Where-Object { $_.PNPDeviceID -match 'VID_(303A|10C4|1A86|0403)' -and $_.Name -match '\(COM\d+\)' })
    $pick = @($found | Where-Object { $_.PNPDeviceID -match 'VID_303A' }) + $found | Select-Object -First 1
    if (-not $pick) { Write-Host 'No board found. Plug in the S3 with a USB DATA cable.'; exit 1 }
    $Port = [regex]::Match($pick.Name, 'COM\d+').Value
}
$s = New-Object System.IO.Ports.SerialPort $Port, 115200
$s.DtrEnable = $false
$s.RtsEnable = $false
$s.ReadTimeout = 1000
$s.Open()
Write-Host "Listening on $Port. Ctrl+C to stop."
if ($Say) { Start-Sleep -Seconds 3; $s.DiscardInBuffer(); $s.Write("$Say`n") }
$until = if ($Seconds -gt 0) { (Get-Date).AddSeconds($Seconds) } else { [datetime]::MaxValue }
try {
    while ((Get-Date) -lt $until) {
        try { $line = $s.ReadLine() } catch [TimeoutException] { continue }
        $w = Get-Word $line
        if ($w) { Write-Host $line.Trim(); Invoke-Sound $w }
    }
} finally { $s.Close() }
