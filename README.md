# AeroStab 航稳

给航展长焦视频用的 Windows 离线增稳工具。默认跟随飞机，识别到编队时优先保留整队。支持左右对比、按帧选段、批量导出和 S-Log3 监看。

**[下载 Windows x64 便携版 v1.3.1 · 213.9 MiB](https://github.com/cz15909681360-create/AeroStab/releases/download/v1.3.1/AeroStab-v1.3.1-Windows-x64.zip)**　·　[版本说明](https://github.com/cz15909681360-create/AeroStab/releases/tag/v1.3.1)　·　[SHA-256 校验文件](https://github.com/cz15909681360-create/AeroStab/releases/download/v1.3.1/AeroStab-v1.3.1-Windows-x64.zip.sha256)

便携版包含 Python 运行环境、FFmpeg 和一份亮天空监看 LUT。完整解压后双击 **AeroStab.exe**，保留旁边的 `_internal` 文件夹。GitHub 的 `Code → Download ZIP` 提供源码，普通用户请使用上方的便携版链接。

## 第一次使用

1. 点 **打开文件夹**，选择原片所在目录。建议将原片放在可写磁盘的独立文件夹里，保留 Sony 同名配套的 `M01.XML` 文件。
2. 选择一条素材，保留 **飞机锁定 → 自动识别 · 整队优先**，点 **分析当前**。首次分析需要生成代理和运动轨迹。
3. 用 **左右对比** 查看效果，空格播放或暂停，按住 B 看原片。在 **裁切框** 视图中，青框标出取景范围，黄框标出目标，橙框提示需要复核。
4. 只导出一段时，用 I 和 O 标记首尾，或按 Ctrl+G 输入从 1 开始、包含首尾的帧号。检查 **按入出点独立取景预览**，然后点 **导出此区间**。导出全片可在 **导出** 页点 **仅导出当前素材**。
5. 成片默认保存在原片目录旁的 `AeroStab\Exports`。例如原片放在 `拍摄\VIDEO`，成片就会出现在 `拍摄\AeroStab\Exports`。同名导出会追加后缀。

## 怎么选模式

| 模式 | 适合的镜头 | 取景方式 |
| --- | --- | --- |
| **飞机锁定** | 单机特写、编队飞行 | 默认模式。单个镜头或独立选段采用固定倍率，可选只锁单机或锁定整队。 |
| 自然跟随 | 想保留缓慢摇摄的镜头 | 固定倍率，允许目标在画面中自然移动。 |
| 全局增稳 | 画面中没有清晰机体 | 根据整个画面的运动减轻抖动。 |

要指定一架飞机，先停在清晰帧，点 **框选区域** 并框住目标，再分析。编队分离、烟带遮挡或逆光时，建议用 **下一异常** 逐段检查。需要保留一段原有运镜时，可选 **区间模式 → 保持原片**。

默认最大放大倍率为 210%，最高可调到 300%。更高倍率会牺牲细节。程序优先保持取景连贯，极端运动时可能短暂出框。检测到可信读出数据时会尝试校正滚动快门。若感觉机翼变形，按 R 对比关闭校正的效果。原片之外的画面无法恢复。

## 颜色、声音与导出

- **识别**　飞机锁定在符合条件的 S-Log3 素材上使用内置亮度转换辅助检查漏检区域。自动识别与自定义监看 LUT 分开工作。
- **监看**　L 切换监看转换。亮天空下可在 **色彩 → 导入 .cube** 中选择 `LUT\AeroStab-SLog3-BrightSky.cube`。这份 LUT 适用于 S-Log3 / S-Gamut3.Cine。
- **调色交付**　默认选择 **保留 Log**，输出 HEVC 4:2:2 10 位 MOV。请保持 LUT 烧录关闭，并在剪辑软件中核对色域与数据电平。增稳会重新编码，请保留原片。
- **普通播放**　可选 H.264 1080p。需要把 Log 转换为 709 时，先确认监看效果，再单独勾选烧录。预览静音，导出保留第一条音轨。
- **性能**　预览吃力时可改用 720p 代理。硬件编码失败时，可勾选 **使用软件编码** 重新导出。

主要针对固定帧率的 Sony MP4 进行验证。其他相机、可变帧率、HDR 或多音轨素材，建议先导出短片检查。软件在本地处理视频，项目目录中的 `Projects`、`Cache` 和 `Reports` 可能含有本机路径、分析数据或代理，分享时请只发送需要的成品。

## 校验下载

便携版未做代码签名。可在 ZIP 所在目录打开 PowerShell，运行下列命令并对照校验值。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\AeroStab-v1.3.1-Windows-x64.zip
```

```text
92ea95003f89b0f876e9009b789173d26b78da84deb3d77c3e1270bb41898b01
```

## 从源码运行

发布环境采用 Windows x64、Python 3.13 和 FFmpeg 8.1.1 Full。先安装 Python 和带 libx264、libx265 编码器的 FFmpeg，确保能在 PowerShell 中执行 `ffmpeg.exe -version`。在仓库根目录运行以下命令。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe src\app.py
```

运行自动测试、离屏界面自检和便携构建可使用以下命令。测试在本地生成短片，无需提供原始素材。

```powershell
.\.venv\Scripts\python.exe -m unittest discover tests
.\.venv\Scripts\python.exe src\app.py --check --layout
.\build.ps1
```

构建结果位于 `outputs\v1.3.1\AeroStab`。脚本使用当前环境中的 FFmpeg，生成程序、运行库与监看 LUT。已有同名输出时会停止，避免覆盖。自行构建的文件哈希可能与上方发布包不同。

## 版本与第三方组件

v1.3.1 将主面板与区间菜单精简为三种模式，保留已有工程中的模式编号，启动时由用户选择素材。公开源码包含运行模块、测试、界面样式、构建脚本和监看 LUT 生成器。

[第三方组件清单](THIRD_PARTY.txt) 列出了发布环境和上游来源。便携包内的 `licenses` 和 `_internal` 目录含第三方许可文本与声明。
