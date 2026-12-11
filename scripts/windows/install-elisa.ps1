#requires -Version 5.1
<#
Installs Python 3.12 and Git for Windows if needed, then installs either
the pinned ELISa 1.0.0 release or upstream dev in a per-user virtual
environment and creates a desktop shortcut. No changes to execution policy.
#>
[CmdletBinding()]
param(
    [ValidateSet('Stable', 'Dev')]
    [string]$Channel
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ($env:OS -ne 'Windows_NT') {
    throw 'Run this script in PowerShell on the Windows PC.'
}

function Update-SessionPath {
    # A child installer cannot update the PATH of an already-open shell.
    # Read the new user and machine values without discarding session entries.
    $pathParts = @(
        [Environment]::GetEnvironmentVariable('Path', 'Machine')
        [Environment]::GetEnvironmentVariable('Path', 'User')
        (Join-Path $env:LOCALAPPDATA 'Microsoft\WindowsApps')
        $env:Path
    )
    $env:Path = (($pathParts -split ';' | Where-Object { $_ } |
        ForEach-Object { [Environment]::ExpandEnvironmentVariables($_) } |
        Select-Object -Unique) -join ';')
}

function Find-Application([string]$Name) {
    Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty Source
}

function Get-Python312 {
    $launcher = Find-Application 'py.exe'
    if (-not $launcher) { return }
    try {
        $version = & $launcher -3.12 --version 2>$null
        if ($LASTEXITCODE -eq 0 -and "$version" -match '^Python 3\.12\.') {
            $launcher
        }
    }
    catch {
        # py.exe can already exist even though Python 3.12 is not installed.
    }
}

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments, [string]$Step)
    & $Program @Arguments
    $exitCode = $LASTEXITCODE
    if ($exitCode -eq 3010 -or $exitCode -eq 1641) {
        throw "$Step requested a restart. Restart the PC, then run this installer again."
    }
    if ($exitCode -ne 0) {
        throw "$Step failed (exit code $exitCode). See the output above."
    }
}

function Get-WinGet {
    Update-SessionPath
    $exe = Find-Application 'winget.exe'
    if ($exe) { return $exe }

    Write-Host 'WinGet is missing. Install or update Microsoft App Installer in the Store.'
    Start-Process 'https://apps.microsoft.com/detail/9nblggh4nns1'
    $null = Read-Host 'Once App Installer is ready, press Enter to continue'
    Update-SessionPath
    $exe = Find-Application 'winget.exe'
    if (-not $exe) {
        throw 'WinGet is still unavailable. Close all terminal windows and retry. If the Store is blocked, use the direct installers in README.txt and rerun.'
    }
    $exe
}

if (-not $Channel) {
    do {
        Write-Host '1. ELISa 1.0.0 (stable, recommended)'
        Write-Host '2. ELISa dev (latest development branch)'
        $choice = (Read-Host 'Choose [1]').Trim()
        if ($choice -notin @('', '1', '2')) {
            Write-Warning 'Enter 1 for stable or 2 for dev.'
        }
    } until ($choice -in @('', '1', '2'))
    $Channel = if ($choice -eq '2') { 'Dev' } else { 'Stable' }
}

if ($Channel -eq 'Stable') {
    $distribution = 'elisa[ui] @ git+https://github.com/mikecokina/elisa.git@7de5396ebbe8bf26f9e75a7cdf039eacc3991adf'
    $environmentName = 'elisa-stable-win'
    $appName = 'ELISa'
    $channelLabel = 'ELISa 1.0.0 (stable)'
} else {
    $distribution = 'elisa[ui] @ git+https://github.com/mikecokina/elisa.git@dev'
    $environmentName = 'elisa-dev-win'
    $appName = 'ELISa dev'
    $channelLabel = 'ELISa dev'
}

$root = Join-Path $HOME $environmentName
$venvPython = Join-Path $root 'Scripts\python.exe'
Update-SessionPath

Write-Host '[1/4] Python 3.12'
$launcher = Get-Python312
if (-not $launcher) {
    $winget = Get-WinGet
    Invoke-Checked $winget @('install','--id','Python.Python.3.12','--exact','--source','winget') 'Python installation'
    Update-SessionPath
    $launcher = Get-Python312
    if (-not $launcher) {
        throw 'Python 3.12 was not found by the Python launcher. Close all terminal windows, reopen PowerShell, check py -3.12 --version, and rerun this installer.'
    }
}

Write-Host '[2/4] Git for Windows'
if (-not (Find-Application 'git.exe')) {
    $winget = Get-WinGet
    Invoke-Checked $winget @('install','--id','Git.Git','--exact','--source','winget') 'Git installation'
    Update-SessionPath
    if (-not (Find-Application 'git.exe')) {
        throw 'Git is not on PATH. Close all terminal windows, reopen PowerShell, check git --version, and rerun this installer.'
    }
}

Write-Host "[3/4] $channelLabel"
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    Invoke-Checked $launcher @('-3.12','-m','venv',$root) 'Virtual environment creation'
}
Invoke-Checked $venvPython @('-m','pip','install','--upgrade','pip') 'pip upgrade'
Invoke-Checked $venvPython @('-m','pip','install','--upgrade',$distribution) "$channelLabel installation"
Invoke-Checked $venvPython @('-m','pip','check') 'Dependency check'

Write-Host '[4/4] Desktop shortcut'
$desktop = [Environment]::GetFolderPath('DesktopDirectory')
if (-not $desktop -or -not (Test-Path -LiteralPath $desktop -PathType Container)) {
    throw 'ELISa installed, but Windows did not return an available desktop folder. Use the launch command in README.txt.'
}
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut((Join-Path $desktop "$appName.lnk"))
$shortcut.TargetPath = $venvPython
$shortcut.Arguments = '-m elisa.ui'
$shortcut.WorkingDirectory = $HOME
$shortcut.Description = "Open $channelLabel"
$shortcut.Save()

Write-Host "Done. Double-click $appName on your desktop."
Write-Host 'Leave its console open while using the app. Local URL: http://127.0.0.1:7860'
