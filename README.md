# 崩坏：星穹铁道 · 工具与实验

面向想用 Codex 推进任务、研究游戏视觉控制或复现实验的玩家和开发者。

## 第一次使用

**[打开中文使用指南](docs/usage.md)**，内含可复制的 PowerShell 命令、安装检查、任务指令和常见问题。

1. 在运行游戏的 Windows 电脑上[下载仓库并安装技能](docs/usage.md#下载仓库)。
2. 用 Codex 打开仓库，先[只读检查一次游戏画面](docs/usage.md#给-codex-下指令)，再按需发送宝箱、常驻活动或货币战争指令。
3. 只想跑脚本可直接看[截图与录制](docs/usage.md#截图与录制)。只想试训练流程可直接运行[离线样例](lumine2/README.md)。

| 我想做什么 | 入口 |
| --- | --- |
| 在 Windows 上安装三月七和 Lumine 2 扩展 | [安装说明与版本](windows/) · [三月七技能](windows/March7thAssistant/SKILL.md) |
| 运行本地视觉路由或批量操作 | [VLX 路由和测试](windows/vlx-decide-test/) · [控制脚本](windows/controls/) |
| 找宝箱、推进常驻活动 | [技能安装](#安装) · [操作示例](#用法示例) |
| 检查货币战争站位、收奖励、安排秘技 | [实机操作笔记](docs/gameplay.md) |
| 试跑 Lumine 2 的数据与权重合并样例 | [离线快速开始](lumine2/) · 无需游戏或 GPU |
| 搭建 Colab 推理、准备星铁微调 | [部署与训练说明](lumine2/README.md) · [TODO](TODO.md) |
| 查看导航失败案例、延迟和本地路由实测 | [研究纪要](docs/lumine2-hsr-paper-discussion.md) |

## Codex 技能

供 Codex 使用的两个技能包，复用三月七小助手的观察、输入、路线和战斗能力，按游戏内实际进度核验结果。

| 技能 | 用途 |
| --- | --- |
| [treasure-opening](treasure-opening/) | 指定区域宝箱与特殊寻宝目标：地图定位、路线移动、交互与收集核验 |
| [star-rail-permanent-events](star-rail-permanent-events/) | 常驻活动、常时传略与往期活动：入口定位、剧情与玩法推进、领奖及完成核验。纯日常清体力使用三月七小助手技能。 |

## 安装

克隆或下载本仓库，将 `treasure-opening/` 和 `star-rail-permanent-events/` 文件夹复制到 Codex 的技能目录 `~/.codex/skills/`。确保 `SKILL.md` 位于同名文件夹内，避免重复嵌套目录，并保留 `references/`、`scripts/` 等配套文件。

也可单独下载整包：[宝箱技能 ZIP](treasure-opening.zip)、[活动技能 ZIP](star-rail-permanent-events.zip)，解压后按同样方式安装。

两个技能相互引用控制参考与探索能力，请一起安装。

## 运行依赖

- 准备可运行的 Windows 游戏环境，按 [Windows 安装说明](windows/README.md) 给指定版本的[三月七小助手](https://github.com/moesnow/March7thAssistant)应用扩展，使用上游源码环境的 Python 和依赖。
- 将 [三月七技能文件](windows/March7thAssistant/SKILL.md) 和扩展安装后 `assets/agent/skills/march7th-assistant/` 下的 `scripts/` 放进 `~/.codex/skills/march7th-assistant/`。Wiki 检索需自备索引，格式见技能说明。部分技能还引用 `references/star-rail-wiki.md` 和 `references/star-rail-wiki-index.md`，这些资料及本地路线图未随仓库分发。
- 活动技能的控制脚本依赖三月七小助手仓库及其运行环境，不是可独立执行的程序。具体启动方式见 [常驻会话说明](star-rail-permanent-events/references/session-control.md)。
- 新版小助手支持用户在「设置 → 杂项」开启「免 UAC 运行」。`m7a.exe --status` 返回 `elevation: task` 时，官方任务和流程无需重复确认；`uac` 才需要用户确认。该功能只对对应安装生效，不自动覆盖直接运行的 Python 活动控制器；控制器优先复用已有会话。
- 活动控制会话的点击、拖动和 OCR 区域使用返回画面的 **1920×1080 归一化坐标**；更换画面布局或地图标定后需重新确认位置。

2026-11-07 已在小助手 v2026.11.7 和真实游戏环境验证：`uac_free: on`、`elevation: task`，运行 `m7a.exe game --after-finish None` 免弹窗成功，退出码为 0。

## 用法示例

安装后在 Codex 中说明目标与范围，例如：

```text
使用 treasure-opening，收集我当前区域剩余的普通宝箱，以地图计数核验。

使用 star-rail-permanent-events，继续当前常时传略活动，完成主流程和常驻奖励领取。

使用 star-rail-permanent-events，只完成这个活动的剧情，保留可观看的剧情，不扩展到全收集。
```

开始前保持游戏可捕获，并避免多个程序同时控制游戏。中断后先确认当前任务和游戏状态再续跑；最终以游戏内目标、计数和奖励状态判断完成。

## 贡献与许可

后续实验见 [TODO](TODO.md)。提交问题时请附版本、复现步骤和预期结果。请先移除 UID、账号、窗口标题中的个人信息及临时服务地址。不要上传登录配置、原始轨迹、模型权重或未脱敏截图。

仓库原创代码采用 [MIT](LICENSE)。第三方项目、模型与游戏素材按各自许可处理。Colab 面板补丁附有[原项目许可](lumine2/LICENSE.agy-colab-panel)。
