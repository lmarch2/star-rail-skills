# Lumine 2 双引擎分工与多楼层导航 v2.1

## 控制分工

- Codex 用提权 `SendInput` 操作 2D 菜单、经营、领奖、地图传送、活动对话和解谜，也负责 `≤15 m` 的短距挪动（如绕门框）及进战后按 `V` 开启自动战斗。读屏用 `PIL.ImageGrab` 或 `CopyFromScreen`，禁止直接使用 GDI `BitBlt`。普通对话可按 `0.3 s` 间隔批量连按 `Space` 10～15 次。
- Lumine 2 通过 `%USERPROFILE%\Lumine2\client\run_with_watchdog.py` 执行 3D 长距离跑图、追踪蓝色或黄色任务菱形、副本跑图追击，以及跨层电梯和楼梯段。每次只交给一个控制者输入。

## 启动前预检

从 `%USERPROFILE%\Lumine2\client\.env` 读取 `MODEL_BASE_URL`，向 `GET <MODEL_BASE_URL>/health` 发起请求。仅当返回 `status == "ok"` 且 `busy == false` 时启动。请求失败或推理端未就绪时，改用可用的本地导航或 Codex 短距操作，或提示恢复推理端。地址以 `.env` 为准，临时隧道地址不得写死。

## PowerShell 调用

在管理员 PowerShell 中进入客户端目录。把本段目标写入 UTF-8 文本文件 `instruction.txt`，限一句短中文且不超过 20 字。读取后转为 Base64，通过 `--instruction-b64` 传入，避免 PowerShell 按 GBK 处理中文。禁止在命令行直接传中文指令。`--log-path` 指向本段日志。

| 导航段 | `--idle-limit` | `--stale-limit` | `--max-steps` |
| --- | ---: | ---: | ---: |
| 同层跑图 | 20 | 15 | 250 |
| 追楼梯菱形或进电梯按 `F` | 20 | 8 | 80 |

```powershell
Set-Location -LiteralPath (Join-Path $env:USERPROFILE 'Lumine2\client')
$instruction = [IO.File]::ReadAllText((Join-Path $PWD.Path 'instruction.txt'), [Text.Encoding]::UTF8).Trim()
$instructionB64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($instruction))
$logPath = 'navigation.log'
$staleLimit = 15
$maxSteps = 250
.\.venv\Scripts\python.exe -u .\run_with_watchdog.py --instruction-b64 $instructionB64 --log-path $logPath --idle-limit 20 --stale-limit $staleLimit -- --game star_rail_events_cn --process-name StarRail.exe --start-delay 0.5 --max-steps $maxSteps
```

模板默认同层档。冷启动允许约 8 步思考，验收看端到端是否到达目标。跨层时将 `$staleLimit` 和 `$maxSteps` 分别改为 `8` 和 `80`，让静止的 2D 选层弹窗约 8 秒交权。

## 多楼层导航闭环

1. **同层最近锚点优先。** 按 `M` 核对目标楼层，直传目标同层最近的可用锚点。落地核对楼层，参考 `M` 地图中玩家蓝箭头尖端的朝向转镜头，把 3D 蓝色或黄色任务菱形转到画面中央，再启动 Lumine 2。
2. **无锚点子层先追踪。** 按 `J` 或 `V` 开启任务追踪，取得原生 3D 菱形，把菱形和通道转入视野后交给 Lumine 2。无标记时只处理锚点旁 `≤15 m`、直视可见的电梯或门洞。窄门框或台阶护栏导致 `stale_frame` 时，Codex 读取末帧，短移 1～2 秒绕障。
3. **退出后判读末帧。** 退出码 `2` 和 `3` 均读取 `_watchdog_last_frame.jpg`，按下表接管。连续楼梯没有切场时也按 `M` 核对目标层高亮。确认到层后，将目标菱形或 NPC 居中，再用同层档接续。

| 退出码 | 末帧与下一步 |
| --- | --- |
| `3`（`scene_transition`） | 无小地图且已进战，按 `V` 自动清怪，回到大世界后重新接续导航。有小地图，按 `M` 核对目标层高亮。 |
| `2`（`stale_frame`） | 出现 2D 选层弹窗，Codex 直接点击目标楼层，等过场结束且小地图恢复，再按 `M` 核对目标层高亮。无弹窗时，按画面微调朝向后补按一次 `F`，或短移绕障。 |

## 收尾核验

每段结束后释放 `W/A/S/D/Shift/F`，核实 Lumine 2 残留的 `run.py` 进程数为 `0`，再交回输入控制权。
