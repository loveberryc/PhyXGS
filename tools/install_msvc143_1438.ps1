$ErrorActionPreference = 'Stop'

$vsInstaller = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vs_installer.exe'
if (-not (Test-Path -LiteralPath $vsInstaller)) {
    throw "vs_installer.exe not found at: $vsInstaller"
}

$installPath = 'C:\BuildTools'
$components = @(
    'Microsoft.VisualStudio.Component.VC.14.38.17.8.x86.x64',
    'Microsoft.VisualStudio.Component.VC.14.38.17.8.x86.x64.Spectre'
)

$args = @('modify','--installPath', $installPath)
foreach ($c in $components) { $args += @('--add', $c) }
$args += @('--passive','--norestart','--wait')

$p = Start-Process -FilePath $vsInstaller -ArgumentList $args -Wait -PassThru
exit $p.ExitCode
