# ComfyUI-DreamFlow-RIFE

独立重构的高速 ComfyUI RIFE 补帧节点，结合 Colab 流式 FFmpeg 管道方案与现代 RIFE 架构，显著消除大分辨率视频在传统 `IMAGE -> CreateVideo -> SaveVideo` 链路中的内存拷贝与重复编码瓶颈。

## 核心提速设计

1. **流式 FFmpeg 直出 `VIDEO`**：推理出的帧直接在 GPU 端量化为 `uint8`，通过后台线程异步写入 FFmpeg（优先使用 `h264_nvenc` 硬编，不可用时自动回退 `libx264`），不再在内存中攒数十 GB 的 `float32 IMAGE` 张量，同时直接省去下游 `CreateVideo` 的二次转换耗时。
2. **滑动窗口 GPU 帧与特征缓存**：每帧源图只上传一次 GPU、只计算一次 `net.encode()` 特征，并在离开滑动窗口后立即释放，支持任意目标帧率（`24 -> 48`、`24 -> 60`、`24 -> 30` 等）且显存占用恒定。
3. **精确 Padding 与 Auto 半尺度光流**：严格对齐 `HolyWu/vs-rife` 的 `modulo`（如 `1344×768`、`2688×1536` 在 `4.9 / 4.25 / 4.26` 下 0 padding）；`scale=auto` 在 `min(h, w) >= 1200` 或 `max(h, w) > 2048` 时自动使用 `0.5` 光流尺度并保持源分辨率合成。
4. **原生支持 `IMAGE` 与 `VIDEO` 双输入**：既可接在 VAE / RelayVSR 解码后的 `IMAGE` 后面，也可直接对 `VIDEO` 进行解码→补帧→编码全流式处理并保留原音轨（`-c:a copy`）与色彩元数据。

## 精选模型清单（已剔除过时架构）

本节点移除了仅支持 2x 的 `v3.6 HD` 及较早期的 `v4.7 / v4.17`，仅保留 5 个兼顾画质与稳定性的现代模型（缺失时首次运行自动原子下载到 `ComfyUI/models/rife/`）：

| 模型选项 | 适用场景 | 说明 |
| --- | --- | --- |
| **`rife425_heavy`**（默认） | **画质优先 / 精品短剧出片** | `4.25` 双倍通道版（5 层 IFBlock 通道数翻倍），精细纹理与大动作边缘保真度最高，且无 `4.26_heavy` 偶发伪影 |
| **`rife425`** | **最稳全能基准** | 社区公认实拍与复杂动作最稳定的版本，减少脸部/手部撕裂，显存开销约为 heavy 的一半 |
| **`rife425_lite`** | 高吞吐 / 省显存 | `4.25` 轻量版，5 尺度结构 + 更低显存占用，兼顾速度与结构稳定性 |
| **`rife49`** | 经典极速 / 对照评测 | 4 层 IFBlock + 轻量 2 层编码器，计算量最小、速度极快，社区长期口碑款 |
| **`rife426`** | 兼容旧工作流权重 | Practical-RIFE 最新版，可直接复用已下载的 `rife426.pth` |

## 安装方式

将整个 `ComfyUI-DreamFlow-RIFE` 目录复制到 ComfyUI 的 `custom_nodes/` 下：

```text
ComfyUI/custom_nodes/ComfyUI-DreamFlow-RIFE/
```

确保运行环境中已安装 `ffmpeg`（以及可选的 `ffprobe`，用于直接处理 `VIDEO` 输入）。重启 ComfyUI 后可在菜单 **`DreamFlow/video` → `DreamFlow RIFE Interpolate`**（节点 ID：`DreamFlowRIFEInterpolate`）找到该节点。

## 在 `h3-video-api.json` 中的替换方式

在 `backend/workflows/h3-video-api.json` 中，可用 **`DreamFlowRIFEInterpolate`** 直接同时替代原有的 **`LCFrameInterpolate` (`39`) + `CreateVideo` (`32`)**：
- `images` ← `ComfySwitchNode` (`31`, 是否超分)
- `audio` ← `MiniMaxH3FiniteSegmentSampler` (`9:2`)
- `video` 输出 → `ComfySwitchNode` (`41`, 是否补帧 `on_true`) → `SaveVideo` (`33`)
