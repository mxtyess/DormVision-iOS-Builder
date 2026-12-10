<#
.SYNOPSIS
  在 Windows 上导出 RealityScannerV1 的 Xcode 工程并推送到 GitHub 触发 macOS 无签名 IPA 构建。
#>
param(
    [string]$UnityExe = "E:\unity\2022.3.62f3c1\Editor\Unity.exe",
    [string]$UnityProject = "E:\Qoder\qoder-cn\Project1\RealityScannerV1",
    [string]$CommitMessage = "chore: update exported Unity iOS Xcode project"
)

$ErrorActionPreference = "Stop"

$iosSupport = Join-Path (Split-Path $UnityExe) "Data\PlaybackEngines\iOSSupport"
if (-not (Test-Path $iosSupport)) {
    Write-Error "未检测到 iOS Build Support：$iosSupport`n请先在 Unity Hub / 团结 Hub 中为 2022.3.62f3c1 安装 'iOS Build Support' 模块后重试。"
}

if (Test-Path (Join-Path $UnityProject "Temp\UnityLockfile")) {
    Write-Error "检测到 Unity 编辑器正在打开该项目，请先保存并关闭 Unity 后再运行导出。"
}

$logFile = Join-Path $UnityProject "Logs\ios_xcode_export.log"
New-Item -ItemType Directory -Force -Path (Split-Path $logFile) | Out-Null

Write-Host "[1/3] 正在配置 iOS ARKit 环境并调用 Unity (-buildTarget iOS) 导出 Xcode 工程..." -ForegroundColor Cyan
$cfgLog = Join-Path $UnityProject "Logs\ios_configure.log"
$cfgProc = Start-Process -FilePath $UnityExe -ArgumentList @(
    "-batchmode",
    "-nographics",
    "-buildTarget", "iOS",
    "-projectPath", "`"$UnityProject`"",
    "-executeMethod", "RealityScanner.EditorTools.Act01IosBuilder.ConfigureIos",
    "-quit",
    "-logFile", "`"$cfgLog`""
) -Wait -PassThru

if ($cfgProc.ExitCode -ne 0) {
    Write-Error "Unity iOS 配置失败 (ExitCode=$($cfgProc.ExitCode))，请检查日志：$cfgLog"
}

$proc = Start-Process -FilePath $UnityExe -ArgumentList @(
    "-batchmode",
    "-nographics",
    "-buildTarget", "iOS",
    "-projectPath", "`"$UnityProject`"",
    "-executeMethod", "RealityScanner.EditorTools.Act01IosBuilder.ExportXcodeProject",
    "-quit",
    "-logFile", "`"$logFile`""
) -Wait -PassThru

if ($proc.ExitCode -ne 0) {
    Write-Error "Unity 导出失败 (ExitCode=$($proc.ExitCode))，请检查日志：$logFile"
}

$exportedDir = Join-Path $UnityProject "Build\iOS_Xcode"
$targetDir = Join-Path $PSScriptRoot "ios_xcode"
if (-not (Test-Path (Join-Path $exportedDir "Unity-iPhone.xcodeproj\project.pbxproj"))) {
    Write-Error "未在 $exportedDir 找到 Unity-iPhone.xcodeproj。"
}

Write-Host "[2/3] 同步 Xcode 工程到 $targetDir ..." -ForegroundColor Cyan
if (Test-Path $targetDir) {
    Remove-Item $targetDir -Recurse -Force
}
Copy-Item $exportedDir $targetDir -Recurse -Force

Write-Host "[3/3] 提交到 Git LFS 并推送 GitHub 触发 macOS IPA 编译..." -ForegroundColor Cyan
Set-Location $PSScriptRoot
git lfs install
git add -A
git commit -m $CommitMessage
if ($LASTEXITCODE -ne 0) { Write-Error "git commit 失败 (ExitCode=$LASTEXITCODE)" }
git push origin main
if ($LASTEXITCODE -ne 0) { Write-Error "git push 失败 (ExitCode=$LASTEXITCODE)" }

Write-Host "完成！请前往 GitHub Actions 查看 Build iOS Unsigned IPA 运行进度并下载 DormVision_iOS_unsigned.ipa。" -ForegroundColor Green
