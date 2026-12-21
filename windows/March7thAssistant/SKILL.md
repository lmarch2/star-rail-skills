---
name: march7th-assistant
description: 在 Windows 上使用三月七小助手的星穹铁道扩展，检查画面、定位导航问题、查阅资料和执行已授权的任务。
---

# 三月七小助手扩展

从本仓库 windows 目录按 README 应用扩展。命令均在 upstream/March7thAssistant 的项目环境中执行。先运行 python main.py --help 检查版本和可用参数。

- 用户只问画面时，优先用 python main.py --observe-image frame.png 分析用户提供的图片。读取游戏当前画面用 python main.py --observe。先检查前台与现有控制端，锁屏、登录验证或已有其他操作者时停止输入。
- 导航前核实地图、楼层、目标和当前画面。用 --navigation-target X Y 指定归一化坐标，或用 --navigation-landmark 指定本地参照图。距离没有缩短时先复核定位。没有匹配的地图资料时不要盲走。
- 宝箱路线用 --treasure-route 指向本机路线。区分接近、出现交互和开箱成功。货币战争先看当前存档、难度和奖励目标，备战先拾取局内奖励，核对角色前后台。自动、加速和快速战斗分别按界面状态确认，避免重复切换。
- 同一时刻只保留一个输入端。先确认允许的领奖和资源范围，结束时释放输入并按画面报告进度。活动与宝箱的详细流程见仓库根目录的 star-rail-permanent-events 和 treasure-opening。

## 本地 Wiki 检索

在应用后的 assets/agent/skills/march7th-assistant 下准备 references/wiki-entries.jsonl。每行一个 JSON 对象，包含 title、category、kind 和 url，可选 alias、summary、tags 和 images。运行 python scripts/search_wiki.py 宝箱 --limit 5。索引和图片由使用者自行提供。
