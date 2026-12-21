# 使用指南

按目标选一条路线即可。只想让 Codex 做任务，完成第一、二节就能开始。

| 目标 | 从哪里开始 | 怎么判断成功 |
| --- | --- | --- |
| 找宝箱、做活动、检查货币战争 | [安装技能](#安装技能) → [给 Codex 下指令](#给-codex-下指令) | 能读出当前画面，完成后能核对计数 |
| 用脚本截取游戏画面 | [截图与录制](#截图与录制) | 生成一张 960×540 的截图 |
| 录制跑图操作，构建微调数据 | [录制一段跑图](#录制一段跑图) | 生成含有效帧的训练清单 |
| 仅测试训练脚本 | [离线样例](../lumine2/README.md) | 无需 Windows、游戏或 GPU，看到 `DRY_RUN OK` |
| 使用本地 VLX 模型 | [路由与基准](../windows/README.md#vlx-路由和基准) | 先跑离线测试，再以 dry-run 观察一轮 |

## 下载仓库

Windows 上准备 Git、Python 3.12 和 PowerShell。需要 Codex 操作游戏时，请在运行游戏的这台机器上打开 Codex。下面的命令按首次安装编写，在同一个 PowerShell 窗口里分段执行。若已有项目，进入仓库根目录，只执行最后一行设置路径。

```powershell
git clone https://github.com/lmarch2/star-rail-skills.git
Set-Location star-rail-skills
$repo = (Get-Location).Path
```

若用 GitHub 的 **Code → Download ZIP**，请先解压，进入包含 README.md 和 windows 文件夹的目录，再设置 `$repo`。安装扩展仍会用到 Git。下文每组命令若有报错，先停下来处理该错误。

## 安装技能

### 1. 准备三月七小助手

这一组命令在仓库下新建独立副本，不修改已有的小助手安装。先确认 `uv --version` 可用，缺少 uv 时可执行 `py -3.12 -m pip install uv` 后重新打开终端并设置 `$repo`。

```powershell
Set-Location "$repo\windows"
git clone https://github.com/moesnow/March7thAssistant.git upstream/March7thAssistant
git -C upstream/March7thAssistant checkout --detach 1e77d594ff4f887ea5b62e2c191c2b983cea1903
git -C upstream/March7thAssistant submodule update --init --recursive
py -3.12 apply.py March7thAssistant --check
py -3.12 apply.py March7thAssistant
$m7 = "$repo\windows\upstream\March7thAssistant"
Set-Location $m7
uv sync --frozen --python 3.12
& ".\.venv\Scripts\python.exe" main.py --help
```

检查输出中有 `Checked`、`Applied`，帮助里有 `--observe`。扩展只应用一次。后续使用可直接进入这个目录。

### 2. 把三个技能放到 Codex 的技能目录

以下命令会跳过已安装的同名技能，保留原有配置。如果已有同名旧版，请先比较内容，尤其是三月七的 Wiki 资料。

```powershell
Set-Location $repo
$skills = Join-Path $HOME ".codex\skills"
New-Item -ItemType Directory -Force -Path $skills | Out-Null
foreach ($name in "treasure-opening","star-rail-permanent-events") {
    $dest = Join-Path $skills $name
    if (Test-Path $dest) { Write-Host "Already exists: $dest"; continue }
    Copy-Item -Recurse -Path "$repo\$name" -Destination $dest
}
$assistant = Join-Path $skills "march7th-assistant"
if (!(Test-Path $assistant)) {
    Copy-Item -Recurse "$repo\windows\March7thAssistant\overlay\assets\agent\skills\march7th-assistant" $assistant
    Copy-Item "$repo\windows\March7thAssistant\SKILL.md" $assistant
}
Get-ChildItem "$skills\*\SKILL.md" | Where-Object { $_.Directory.Name -in "march7th-assistant","treasure-opening","star-rail-permanent-events" }
```

应列出三个 SKILL.md。Wiki 检索需另备[本地索引](../windows/March7thAssistant/SKILL.md#本地-wiki-检索)，部分宝箱路线还需要地图或参照图。只检查当前画面可以先跳过这些资料。

## 给 Codex 下指令

打开星铁并进入游戏。在 Windows 上用 Codex 打开本仓库，新建会话。先发下面这段，核对它读到的地图、菜单或任务名称。

```text
使用 march7th-assistant。小助手在当前仓库的 windows/upstream/March7thAssistant，
使用该目录 .venv 中的 Python。先检查有没有正在运行的控制器。
只观察一次当前游戏画面，告诉我现在在哪、能看到哪些任务。不要点击或按键。
```

确认画面正确后，选择一条指令发送。把区域、活动和编队换成自己的目标。

**宝箱**

```text
使用 treasure-opening，只收集我当前地图的普通宝箱。
先记下地图计数，开完再核对。找不到路线时告诉我缺哪张地图或参照图。
```

**常驻活动**

```text
使用 star-rail-permanent-events，继续我当前打开的常时传略活动。
先完成当前关卡，领取已解锁的常驻奖励。不要消耗星琼或燃料。
结束时列出完成的目标和实际领到的奖励。
```

**货币战争**

```text
使用 march7th-assistant，继续当前货币战争存档，目标是拿剩余星琼。
先看奖励页列出未完成条件，再选对应玩法。备战时收完奖励球，
逐个核对角色前后台，快速战斗已开启就保持。结算后核对余额和领取明细。
```

同一时间只保留一个控制端。要接手时发「停止输入，释放按键，告诉我当前关卡和未领项目」，等对方确认已释放后再操作。开发者手动接管见[会话协议](../star-rail-permanent-events/references/session-control.md)。

## 截图与录制

这一节可独立使用。完成[下载仓库](#下载仓库)后安装 Lumine 2 客户端。仅截图和录制无需模型服务。

```powershell
Set-Location "$repo\windows"
git clone https://github.com/LumineResearch/Lumine2.git upstream/Lumine2
git -C upstream/Lumine2 checkout --detach 149cc3eef35ed3289e6f9b0322eeb4cd749dea47
py -3.12 apply.py Lumine2 --check
py -3.12 apply.py Lumine2
$client = "$repo\windows\upstream\Lumine2\client"
py -3.12 -m venv "$client\.venv"
$python = "$client\.venv\Scripts\python.exe"
& $python -m pip install -e $client
```

游戏需在主屏全屏显示，比例为 16:9。执行下行后，在 5 秒内切回游戏。这里的 `x` 只截图。

```powershell
Start-Sleep -Seconds 5; & $python "$repo\windows\controls\coinGame.py" "x"
```

打开 `windows\controls\outputs\coinGame0.jpg` 检查结果。同名文件会被下一次运行覆盖。控制脚本的 `wait` 可能自动点击，纯观察只用 `s` 或 `x`。其他动作见[脚本说明](../windows/README.md#windows-操作脚本)。

## 录制一段跑图

沿用上一节的客户端环境。只在自己的游戏窗口录制，避开登录、聊天和个人信息页面。

```powershell
Set-Location $client
& $python hsr_recorder.py --calibrate
```

切回游戏，按 F9 开始，水平转动视角一整圈后再按 F9 结束标定。待程序退出后运行下面的录制命令。

```powershell
& $python hsr_recorder.py --tag overworld_chest
```

F9 开始或暂停，F8 标记重点，F10 结束。先录一小段正常跑图，再生成清单。

```powershell
& $python hsr_dataset_builder.py --root recordings --profile 3d_only
Get-Content .\recordings\built_dataset\stats.json
```

确认 `train` 大于 0。训练时保留整个 recordings 目录，将 `--dataset-dir` 指向其中的 built_dataset。只有一段有效记录时验证集可能为空。下一步见[训练和合并说明](../lumine2/README.md)。原始录制和截图请保留在本机。

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| Codex 找不到技能 | 检查目录是否多套了一层，确认三个 SKILL.md 都在各自的技能根目录，再新建会话 |
| 出现 Unexpected 或 File exists | 核对固定版本和是否已经应用过扩展。需要重装时另建干净副本，保留旧配置和录制 |
| Focus StarRail.exe first | 在倒计时结束前切回游戏，必要时把等待时间加长 |
| No module named lumine2_client | 使用上文的客户端虚拟环境及其 Python，确认已执行可编辑安装 |
| 窗口重开后变量为空 | 在仓库根目录重新设置 `$repo`，再按对应章节重设 `$client` 和 `$python`，无需重新克隆 |
