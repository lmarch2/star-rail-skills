# Lumine 2 星铁实验

这套工具把三个步骤拆开了。先用两条合成记录检查数据格式，再按需搭建推理服务，最后用自己采集的连续操作做微调。仓库没有训练好的星铁权重。[研究记录](../docs/lumine2-hsr-paper-discussion.md)第六节有实机延迟、导航失败和本地路由的案例。

## 先在本机跑通样例

从仓库根目录进入本目录。建议使用 Python 3.11 及以上版本的独立环境。

```bash
cd lumine2
python -m pip install torch pillow numpy safetensors pytest
python train/colab_train_hsr_lora.py --dataset-dir examples --prompt-file examples/prompt.txt --model-dir models/Lumine2 --output-dir runs/demo --dry-run
python -m pytest -q train/test_offline.py
```

预期看到 `train_windows` 为 1、`DRY_RUN OK` 和三项测试通过。dry-run 只做分窗统计并打印目标层表达式，不打开图片、不加载模型。测试另行检查动作编码和微型权重合并。样例中的图片路径是占位符。

## 准备自己的数据

**从 Windows 录制数据开始**。按 [Windows 说明](../windows/) 安装 Lumine2 扩展，在上游 client 目录执行 `python hsr_dataset_builder.py --root recordings --profile 3d_only`。将完整 recordings 目录保留在本机或复制到训练机，训练时把 `--dataset-dir` 指向其中的 `built_dataset`。脚本直接读取 image、episode 和已编码的 action，按文件顺序分组，图片相对于 recordings 查找。只复制 JSONL 会丢失图片。构建器按片段划分验证集，正式评估还需按路线隔离。

**手工准备数据**。在 `data/` 下建立 `train.jsonl`、可选的 `val.jsonl` 和 `frames/`。照 [两帧样本](examples/train.jsonl) 每行写一帧。

| 字段 | 约定 |
| --- | --- |
| episode_id、ts_ms | 同一段操作共用一个 ID，按毫秒时间戳排序。按完整路线划分训练和验证集 |
| frame | 相对 JSONL 所在目录的图片路径，训练时会缩放为 1280×720 |
| instruction | 当前目标，窗口使用末帧的指令 |
| action | dx、dy、wheel 和 6 个按时间排列的按键切片。以每秒 5 帧采样时，每帧对应 200 毫秒内的 6 个切片。空字符串代表该切片没按键 |

低频截图与批量按键只能说明大致意图。训练移动和视角控制时，要同步记录每帧和输入时间，保留停步、转向与纠错。界面点击和对话轨迹单独做路由评测。

## GPU 训练与合并（实验中）

使用与 [Lumine2](https://github.com/LumineResearch/Lumine2) 权重兼容的 CUDA PyTorch、Transformers、PEFT 和 Accelerate。将完整模型放在 `models/Lumine2/`，用匹配客户端的系统提示词替换样例提示词，保留 `<thinking_mode>` 和 `<instruction>`。先用小数据集跑一轮。

```bash
python -m pip install transformers peft accelerate
python train/colab_train_hsr_lora.py --model-dir models/Lumine2 --dataset-dir data --prompt-file data/prompt.txt --output-dir runs/hsr --epochs 1
python train/merge_hsr_lora_inplace.py --base-dir models/Lumine2 --adapter-dir runs/hsr/final_adapter --out-dir runs/merged
```

默认窗口 16 帧，步长 8，监督末尾 6 帧。显存有限时可安装 bitsandbytes 并加 `--qlora-4bit`。训练保存适配器，验证集目前只统计窗口数。合并会读取原始分片并把结果写入**独立空目录**，请勿把输出指向底模。检查 `hsr_merge_report.json`，再用 SASH 加载并验证动作输出。完整 GPU 训练和合并后的实机表现仍待验证。

## 可选的 Colab 推理服务

仅需要安装脚本时，将 [setup 脚本](colab-lumine2-setup.sh) 上传到自己的 Colab GPU 运行时，执行 `!bash /content/colab-lumine2-setup.sh`。加 `--start` 会启动服务并通过 Cloudflare 临时隧道暴露公网端口。请勿分享地址或日志，结束后关闭运行时。GPU 可能产生费用。

如需从 Mac 管理运行时，在本目录使用 Node.js 22+、Git 和下列命令。补丁给 [agy-colab-panel](https://github.com/cyscjl/agy-colab-panel) 增加独立 CLI，保留[上游许可](LICENSE.agy-colab-panel)。

```bash
git clone https://github.com/cyscjl/agy-colab-panel.git
git -C agy-colab-panel checkout --detach e163a0f674c852d4586edc011dc1b1831b883555
git -C agy-colab-panel apply ../standalone-panel.patch
node agy-colab-panel/bin/colab-panel.mjs --help
node colab-lumine2-up.mjs --help
```

按补丁生成的 `agy-colab-panel/CLI_GUIDE.md` 在本机配置自己的 OAuth 客户端并登录。只在独占的实验运行时操作。

- `node colab-lumine2-up.mjs --status` 查看实例和服务状态。
- `node colab-lumine2-up.mjs --gpu G4 --no-snipe --no-keepalive` 使用已有匹配实例，安装并启动服务和公网隧道。
- `node patch-colab-hsr.mjs` 会修改第一个已连接运行时中的 SASH 源文件并重启 8000 端口的服务。仅在确认目标且只有一个运行时连接时执行。补丁依赖上游源码布局，增加星铁按键白名单和按请求切换动作模式的能力。
- `node colab-lumine2-up.mjs --stop --gpu G4` 会释放匹配的实例，提前保存需要的文件。

Windows 客户端需要单独适配游戏配置。启动脚本打印的路径假设客户端位于用户目录的 Lumine2/client 下。
