# 地下停车场车辆与减速带跟踪

使用 Meta **SAM 3** 的原生视频模型，以文本提示检测、分割并连续跟踪车辆和路面减速带。提供本机网页、逐帧预览、轨迹和掩码导出。只加载一份 SAM 3 权重。

[完整标注视频 · 6 分 52 秒](demo/tracked.mp4) · [精选 · 46 秒](demo/highlights.mp4) · [全片轨迹](demo/tracks.json)

![停车场跟踪示例，橙色为减速带，其他颜色为车辆](demo/preview.jpg)

## 录像与结果

示例来自 640 × 480 的地下停车场录像，帧率约 9.99 FPS。全片使用同一录像的两次 SAM 3 推理结果按帧合并。完整视频和精选保留原画面及跟踪标注。仓库不含单独的未标注原录像。

| 指标 | 全片统计 |
| --- | ---: |
| 总帧数 | 4,119 |
| 有车辆掩码的帧数 | 4,014 |
| 同时有车辆和减速带掩码的帧数 | 1,181 |

[逐帧校验记录](demo/checks.json) 包含减速带出现的帧区间。统计反映模型输出，不能直接推断真实车辆数或准确率。轨迹在遮挡、离场和重新入画后可能发生编号变化。

## 本机运行

在 Linux、Python 3.10 和 NVIDIA RTX 5060 Ti 16 GB 上测试。需要支持 BF16 的 NVIDIA 显卡、匹配的驱动，以及支持 libx264 的 FFmpeg。推理无需通过外部 API 上传视频。

```bash
git clone https://github.com/zhoudq-02/visual_inspection.git
cd visual_inspection
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
ffmpeg -version
```

在 [Meta SAM 3 模型页](https://huggingface.co/facebook/sam3) 按要求申请访问，下载 **sam3.pt** 到 `models/sam3.pt`。也可用环境变量 `SAM3_CHECKPOINT` 指定文件路径。模型权重未纳入仓库。

```bash
python server.py
```

打开 [http://127.0.0.1:7860](http://127.0.0.1:7860)，选择本地视频，点击「开始跟踪」。若端口已占用可用 `PORT=7861 python server.py`。视频上传请求上限为 512 MiB，优先使用 H.264 MP4。当前服务只绑定本机，每次处理一个任务。

| 输入提示 | 用途 |
| --- | --- |
| `car, speed bump` 或 `车辆，减速带` | 同时跟踪两类目标 |
| `speed bump` 或 `减速带` | 仅跟踪条纹减速带 |
| `car` 或 `车辆` | 仅跟踪车辆 |

支持一到两个类别。每类使用独立时序状态，共享权重和输入画面。按需读取视频，最多缓冲 15 帧。连续 90 帧未输出且待输出帧也没有可见掩码的目标会被释放。

减速带提示词为 `striped speed bump on the road`。为减少防撞护柱和车位挡块的误报，过滤宽度小于画面 15% 或宽高比低于 1.7 的候选。远距离、斜视和无条纹的减速带可能漏检。双类别处理比较耗时，主要适合离线分析。

## 接口与数据格式

```bash
curl -sS -N http://127.0.0.1:7860/track/video \\
  -F video=@your-video.mp4 -F 'query=car, speed bump' | tail -n 1
```

接口逐行返回 JSON。最后一行的 `token` 对应本地 `outputs/tracking/<token>/`，也可通过网页下载。单帧位置均相对处理后的画面，最大 1920 × 1080，左上角为原点。

- `tracked.mp4` 包含框、编号、中心和掩码，无音轨。
- `tracks.json` 从第 0 帧开始。每条记录含类别、编号、可见像素数、中心和框。框的右边界、下边界不包含在框内。
- `masks.zip` 每帧一个 16 位单通道 PNG，读取时使用 `cv2.IMREAD_UNCHANGED`。0 是背景，其余像素值对应 JSON 的 `id`。默认双类别顺序下，车辆为奇数，减速带为偶数。重叠时保留车辆像素。

## 测试与来源

```bash
python tests/test_masks.py
python tests/test_video.py your-video.mp4  # 传入包含条纹减速带的短片，需要 GPU、FFmpeg 和权重
```

推理使用 [Meta SAM 3](https://github.com/facebookresearch/sam3/tree/8a0d491a3db545df8ef4a72893a01dbb5de8a33d)。仓库中的 `vendor/sam3` 包含对应版本的推理代码、词表及必要的数据结构，适用 [SAM License](vendor/sam3/LICENSE)。使用前请阅读并遵守许可条款。
