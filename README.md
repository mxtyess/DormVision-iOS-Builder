# DormVision iOS Builder (ARKit LiDAR + YOLO26n CoreML)

本仓库用于通过 **Windows Unity 导出 Xcode 工程 → GitHub Actions macOS Runner 无签名编译 `.ipa` → Sideloadly 免费自签装入 iPhone 16 Pro**，无需本地 Mac 设备与付费 \$99 开发者账号。

## 功能特性
- **ARKit 激光雷达 3D 网格扫描**（`LidarMeshController` + `ARMeshManager`）
- **原生 iOS YOLO26n 目标检测**（`DormVisionIosOnnxBridge.mm` + `onnxruntime-objc` + CoreML ANE 加速）
- **10 件宿舍物品 3D 拆解查看**（含 `05_backpack` → `06_book` 二级下钻）

## 使用步骤（Windows 端 4 步）

1. **安装 Unity iOS 模块**：
   打开 Unity Hub / 团结 Hub，为编辑器 `2022.3.62f3c1` 勾选安装 **iOS Build Support**。
2. **一键导出并推送**：
   关闭 Unity 编辑器后，在仓库根目录运行：
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\Export-And-Push-iOS.ps1
   ```
3. **下载未签名 IPA**：
   推送后 GitHub Actions `Build iOS Unsigned IPA` 会自动在 `macos-15` 上执行 `pod install` 与 `xcodebuild`，完成后在 **Actions → Artifacts** 下载 `DormVision-iOS-Unsigned-IPA`（内含 `DormVision_iOS_unsigned.ipa`）。
4. **Sideloadly 自签安装到 iPhone 16 Pro**：
   - 在 Windows 打开 **Sideloadly**，USB 连接 iPhone 16 Pro。
   - 拖入 `DormVision_iOS_unsigned.ipa`，输入个人免费 Apple ID，点击 **Start**。
   - 首次安装后在 iPhone「设置 → 通用 → VPN 与设备管理」信任开发者证书。
   - 开启 **Sideloadly Daemon** 即可在同 Wi-Fi 下自动续签（7 天有效期，演示/答辩前一天建议手动点一次刷新）。
