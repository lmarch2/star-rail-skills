# 星穹铁道 Windows 工具

各组件可单独使用。以下 PowerShell 命令从 windows 目录运行，使用 Python 3.10 或更新版本。仅含自写代码和增量，按各上游项目的说明安装依赖并遵守其许可。游戏版本变化可能影响界面位置和识别结果。

## 安装扩展

使用独立的上游副本。按需执行其中一组。apply.py 会校验修改前的文件，检查新增文件是否冲突，并在写入前编译 Python 源码。加 --check 可以只检查。

```powershell
git clone https://github.com/LumineResearch/Lumine2.git upstream/Lumine2
git -C upstream/Lumine2 checkout --detach 149cc3eef35ed3289e6f9b0322eeb4cd749dea47
python apply.py Lumine2

git clone https://github.com/moesnow/March7thAssistant.git upstream/March7thAssistant
git -C upstream/March7thAssistant checkout --detach 1e77d594ff4f887ea5b62e2c191c2b983cea1903
python apply.py March7thAssistant
```

changes.json 按文件保存上游内容摘要、从零开始的行区间和替换内容。overlay 是新增文件。两份星铁提示词在安装时复用上游模板。upstream 目录已忽略。

- **Lumine2** 提供视觉提示、推理节奏、录制、数据集构建、离线评估和看门狗。按上游说明配置 client 环境。在 client/config.json 的 games 下加入 star_rail_cn 和 star_rail_events_cn，每项设置 process_name 为 StarRail.exe、instruction 为自己的目标。活动可设置 hybrid_thinking 为 true。先阅读各脚本的 --help。录制仅在获得同意后使用，录制数据保留在本机。
- **三月七** 提供画面观察、导航、宝箱、货币战争与测试。用法见 [技能说明](March7thAssistant/SKILL.md)。地图、路线、Wiki 索引和参照图需自备。

## VLX 路由和基准

在 vlx-decide-test 目录创建 .venv，安装 Pillow 后可离线运行单元测试。测试使用模拟模型和临时生成的图片。

```powershell
python -m unittest discover -q
```

推理需自行准备 VLX-Decide-1.0-2B 同名目录、模型运行库、兼容的 CUDA、PyTorch、Transformers、bitsandbytes 和 FLA。用 ./start_vlx_server.ps1 start 启动本机服务，结束用 stop。用 python hsr_router_client.py --image frame.jpg --ocr-json texts.json 读取本地输入。省略 OCR 文件时会调用三月七目录下的 .venv。bench_hsr.py 和 bench_accel.py 使用 frames 下的自备样本，文件名和标签见 bench_hsr.py 的 truth。基准结果随硬件和样本而变。

hsr_local_autopilot.py 使用仓库根目录 star-rail-permanent-events 的会话协议。先用 --session 指向自己的会话目录，附加 --dry-run --max-ticks 1 观察一次。去掉 --dry-run 后可发出真实输入。

## Windows 操作脚本

在已安装 lumine2_client、psutil、numpy 和 opencv-python 的环境运行。使用主屏全屏 16:9，执行时游戏须在前台。可先在 PowerShell 执行下行，再在三秒内手动切回游戏。该例仅截图，输出在 controls/outputs。

```powershell
Start-Sleep -Seconds 3; python controls/jadeRO.py "s"
```

jadeRO 用于基本观察和操作，jadeMap 支持地图裁剪与拖动。du21、du21short、du21pw 和 x6screen 用于差分宇宙，pw 使用 PrintWindow。coinGame 和 coinBar 用于货币战争全屏和底栏观察。farm 用于重复操作。它们按空格分隔动作，单次执行后退出。

- s 和 x 通常输出 768×432 和 960×540 的 JPEG。裁剪版的输出尺寸不同。
- _0.6 等待 0.6 秒。x6screen 支持 n 缩略图、t 顶部裁剪、按键名和按键名:秒数。
- 数字对 X,Y 会按 960×540 坐标点击，第三个数字表示滚轮步数。部分脚本的 wait 会根据像素自动点击，hit 会直接按鼠标左键。请先检查界面和坐标，避免误操作。speed 不切换倍速。

每次只使用一个控制端。请勿公开本地配置、屏幕图像、录制、运行日志或会话文件。
