"""复用小助手的截图、OCR 与输入接口执行宝箱路线。"""
import time


class TreasureGame:
    # 仅匹配所选品质的完整交互名称，不把“调查”“对话”等当作开箱。
    CHEST_TEXT_BY_TYPE = {
        "basic": ("普通的战利品", "普通战利品"),
        "bountiful": ("丰厚的战利品", "丰厚战利品"),
        "precious": ("贵重的战利品", "贵重战利品"),
    }
    INTERACTION_CROP = (0.5, 0.25, 0.45, 0.5)

    def __init__(self, auto, screen, checkpoint, chest_types=("basic",)):
        self.auto = auto
        self.screen = screen
        self.checkpoint = checkpoint
        self.chest_text = tuple(text for kind in chest_types for text in self.CHEST_TEXT_BY_TYPE[kind])
        self._map_locators = {}
        self.last_balloon_result = None
        self.last_navigation_result = None

    def wait(self, seconds, after_segment=None):
        remaining = seconds
        opened_chest = False
        while remaining > 0:
            self.checkpoint()
            interval = min(0.2, remaining)
            time.sleep(interval)
            remaining -= interval
            if after_segment:
                status = after_segment()
                if status == "unconfirmed":
                    return status
                opened_chest = opened_chest or status == "opened"
        return "opened" if opened_chest else None

    def require_world(self):
        self.checkpoint()
        if not self.screen.check_screen("main"):
            self.wait(.4)
            if not self.screen.check_screen("main"):
                raise RuntimeError("当前不是大世界主界面，宝箱路线已停止；不会自动处理战斗或解谜")

    def matches(self, template):
        return bool(self.auto.find_element(
            template["image"], "image", 0.9, crop=template["crop"],
        ))

    def condition_visible(self, condition):
        if "image" in condition:
            return self.matches(condition)
        return bool(self.auto.find_element(
            condition["text"], "text", include=False, crop=condition["crop"],
        ))

    def wait_for(self, condition, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.checkpoint()
            if self.condition_visible(condition):
                return
            self.wait(.2)
        raise RuntimeError("操作后未确认目标状态，已停止；不会重复交互")

    def interact(self, step):
        # 目的地证据必须能区分传送两端；已在目标状态时不再触发反向传送。
        if self.condition_visible(step["expect"]):
            return
        self.checkpoint()
        prompt = self.auto.find_element(
            step["text"], "text", include=False, crop=step["crop"],
        )
        if not prompt:
            raise RuntimeError(f"未找到指定交互：{step['text']}")
        if self._click_prompt(prompt) is False:
            raise RuntimeError(f"交互输入失败：{step['text']}")
        self.wait_for(step["expect"], step["timeout"])

    def jump(self, step):
        if self.condition_visible(step["expect"]):
            return
        if not self.condition_visible(step["when"]):
            raise RuntimeError("Jump 起跳位置不匹配，已停止")
        # 复用已标定的方向键 + 左键跳跃，不把小游戏当作大世界行走。
        # 每次起跳后核验落点，不在失败时重复跳跃。
        finish_at = time.perf_counter() + step["seconds"]
        try:
            if self.auto.input_handler.press_key_down(step["key"]) is False:
                raise RuntimeError("Jump 方向输入失败")
            first_jump = time.perf_counter()
            for index in range(step.get("count", 1)):
                fire_at = first_jump + index * .18
                if fire_at >= finish_at:
                    raise RuntimeError("Jump 动作超时，已停止")
                time.sleep(max(0, fire_at - time.perf_counter()))
                # 输入耗时包含在动作时长内；迟到时不补发双跳。
                if self.auto.input_handler.press_mouse(
                        .02, pause=False, deadline=min(fire_at + .04, finish_at)) is False:
                    raise RuntimeError("Jump 跳跃输入未完成，已停止")
            time.sleep(max(0, finish_at - time.perf_counter()))
        finally:
            self.auto.input_handler.press_key_up(step["key"])
        self.wait_for(step["expect"], step["timeout"])

    def _map_locator(self, step):
        from utils.treasure_map import TreasureMapLocator
        key = (step["image"], step["metadata"])
        if key not in self._map_locators:
            self._map_locators[key] = TreasureMapLocator(*key)
        return self._map_locators[key]

    def _locate_map(self, locator, **kwargs):
        import cv2
        import numpy as np
        self.auto.take_screenshot()
        return locator.locate(cv2.cvtColor(np.asarray(self.auto.screenshot), cv2.COLOR_RGB2BGR), **kwargs)

    def _navigation_screen(self, target, map_key=None):
        """按界面证据切图；漏开地图最多补按一次，退出地图不重复 Esc。"""
        if self.screen.check_screen(target):
            return
        source = "main" if target == "map" else "map"
        if not self.screen.check_screen(source):
            raise RuntimeError(f"地图切换前界面未知，目标 {target}；请观察当前弹窗后继续")
        if target == "map" and map_key is None:
            from module.config import cfg
            map_key = cfg.get_value("hotkey_map", "m")
        for attempt in range(2 if target == "map" else 1):
            if self.auto.press_key(map_key if target == "map" else "esc", .12) is False:
                raise RuntimeError("地图切换输入失败")
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                self.wait(.15)
                if self.screen.check_screen(target):
                    self.wait(.25)  # 图标出现后留出动画稳定时间，再做 SIFT 或移动。
                    return
            # 实测遇到主界面漏接地图键；仅在仍确认是主界面时补按一次。
            if target != "map" or attempt or not self.screen.check_screen("main"):
                break
            if self.auto.logger:
                self.auto.logger.info("地图未打开且仍在主界面，补按一次地图键")
        raise RuntimeError(f"地图切换到 {target} 超时；已停止，不再重复按键")

    def navigate(self, step, after_segment=None, on_progress=None):
        """共用导航入口；保留真实结果，未到达时终止后续交互。"""
        from tasks.exploration.navigation import run_navigation, run_visual_navigation

        self.last_navigation_result = None
        runner = run_navigation if step["type"] == "navigate" else run_visual_navigation
        if step["type"] == "navigate" and "level_connections" in step:
            from tasks.exploration.navigation_levels import run_level_navigation
            runner = run_level_navigation
        options = {"on_progress": on_progress} if runner is run_navigation else {}
        result = runner(self, step, after_segment=after_segment, **options)
        self.last_navigation_result = result
        if on_progress:
            on_progress(result)
        if result["status"] != "arrived":
            raise RuntimeError(f"导航未到达目标：{result['status']}")
        return result

    def check_region(self, template):
        self._navigation_screen("map")
        matched = self.matches(template)
        self._navigation_screen("main")
        if not matched:
            raise RuntimeError("当前地图与路线区域截图不匹配，请先到达路线要求的区域")

    def use_treasure_sensor(self):
        """在背包中使用当前版本的普通宝箱探测道具。"""
        self.checkpoint()
        self.screen.change_to("bag_consumables")
        item = self.auto.find_element(
            ("感应力学探测棒", "能量传感器"), "text", include=True,
            crop=(0, 0, 1, 1), max_retries=10,
        )
        if not item:
            return "not_found"
        if self.auto.click_element_with_pos(item) is False:
            return "unconfirmed"
        if not self.auto.click_element(
                "./assets/images/zh_CN/base/use.png", "image", .9,
                max_retries=10):
            return "unconfirmed"
        if not self.auto.click_element(
                "./assets/images/zh_CN/base/confirm.png", "image", .9,
                max_retries=10):
            return "unconfirmed"
        # 部分版本会再弹一次确认框；没有第二个确认框时直接继续。
        self.auto.click_element(
            "./assets/images/zh_CN/base/confirm.png", "image", .9,
            max_retries=2,
        )
        self.screen.change_to("main")
        return "used"

    def execute(self, step, after_segment=None):
        self.checkpoint()
        kind = step["type"]

        def scan_after_step():
            if not after_segment:
                return None
            status = after_segment()
            return status if status in {"opened", "unconfirmed"} else None

        if kind == "move":
            self.require_world()
            walk_seconds = step["seconds"]
            sprint = bool(step.get("fhoe_sprint") and walk_seconds > 2)
            # Fhoe-Rail 的长距离移动先步行约 1 秒，再保持 Shift 疾跑；
            # 保留这段起步时间，避免直接按住 Shift 造成路线提前结束。
            remaining = (round((walk_seconds - 1) / 1.53, 4) + 1
                         if sprint else walk_seconds)
            elapsed = 0.0
            sprint_held = False
            opened_chest = False
            try:
                while remaining > 0:
                    # 卡点位于持键之外；前台模式暂停时也不会继续行走。
                    self.checkpoint()
                    if sprint and elapsed >= 1:
                        # Fhoe-Rail 持续按住 Shift 疾跑；暂停时输入后端会释放
                        # 所有按键，因此每段移动前都重新确认 Shift 处于按下状态。
                        if self.auto.press_key_down("shift") is False:
                            raise RuntimeError("疾跑输入失败")
                        sprint_held = True
                    interval = min(0.2, remaining)
                    completed = self.auto.press_key(step["key"], interval)
                    if completed is False:
                        raise RuntimeError("移动输入被中断，请回到路线起点后重试")
                    remaining -= interval
                    elapsed += interval
                    if after_segment:
                        if sprint_held:
                            self.auto.input_handler.press_key_up("shift")
                            sprint_held = False
                        status = after_segment()
                        if status == "unconfirmed":
                            return status
                        opened_chest = opened_chest or status == "opened"
            finally:
                self.auto.input_handler.press_key_up(step["key"])
                if sprint_held:
                    self.auto.input_handler.press_key_up("shift")
            return "opened" if opened_chest else None
        elif kind in {"navigate", "vision_navigate"}:
            self.navigate(step, after_segment=after_segment)
            return scan_after_step()
        elif kind == "map_move":
            from module.config import cfg
            from utils.treasure_map import follow_waypoints

            self.require_world()
            locator = self._map_locator(step)
            map_key = cfg.get_value("hotkey_map", "m")

            def observe():
                started = time.monotonic()
                self._navigation_screen("map", map_key)
                opened = time.monotonic()
                try:
                    if "registration_pan" in step:
                        start, end = step["registration_pan"]
                        if self.auto.drag_mouse(start, end, .7) is False:
                            raise RuntimeError("地图定位拖图失败")
                        self.wait(.6)
                    observation = self._locate_map(locator)
                    if (observation.get("status") == "not_localized"
                            and observation.get("reason") == "insufficient_registration"):
                        if self.auto.logger:
                            self.auto.logger.info(f"地图配准不足，0.3s 后复查一次：quality={observation.get('quality')}")
                        self.wait(.3)
                        observation = self._locate_map(locator)
                        if self.auto.logger:
                            self.auto.logger.info(f"地图配准复查：status={observation.get('status')}，"
                                                  f"reason={observation.get('reason')}，quality={observation.get('quality')}")
                    return observation
                finally:
                    located = time.monotonic()
                    self._navigation_screen("main", map_key)
                    if self.auto.logger:
                        self.auto.logger.info(f"地图定位耗时：开图 {opened-started:.2f}s，"
                                              f"定位 {located-opened:.2f}s，关图 {time.monotonic()-located:.2f}s")

            result = follow_waypoints(
                step["waypoints"], observe,
                lambda direction, seconds: self.execute(
                    {"type": "move", "key": direction, "seconds": seconds}, after_segment=after_segment),
                step["directions"], self.checkpoint,
                report=self.auto.logger.info if self.auto.logger else None,
                tolerance=step.get("tolerance", 12),
            )
            if result["status"] == "unconfirmed":
                return "unconfirmed"
            return scan_after_step()
        elif kind == "map_marker":
            from utils.treasure_map import focus_map_marker
            if not self.screen.check_screen("map"):
                raise RuntimeError("锚点选择需要先打开已标定的地图")
            locator = self._map_locator(step)

            def drag(start, end):
                if self.auto.drag_mouse(start, end, .7) is False:
                    raise RuntimeError("锚点拖图失败")
                self.wait(.6)

            point = focus_map_marker(
                step["marker"], lambda: self._locate_map(locator, marker_ids=[step["marker"]], require_player=False),
                drag, self.checkpoint, step.get("registration_pan"),
            )
            if self.auto.logger:
                self.auto.logger.info(f"底图锚点 {step['marker']} 已定位：({point[0]:.2f}, {point[1]:.2f})")
            if self.auto.mouse_click(round(point[0]), round(point[1])) is False:
                raise RuntimeError("锚点点击失败")
        elif kind == "wait":
            return self.wait(step["seconds"], after_segment=after_segment)
        elif kind == "interact":
            self.interact(step)
        elif kind == "wait_for":
            self.wait_for(step["expect"], step["timeout"])
        elif kind == "jump":
            self.jump(step)
        elif kind == "gold_balloon":
            from utils.treasure_balloon import run
            evidence = self.last_balloon_result = {
                "expect": step["expect"], "expect_kind": step.get("expect_kind", "state"),
                "hit_confirmed": False, "reward_confirmed": False,
            }
            if not self.condition_visible(step["when"]):
                raise RuntimeError("金气球玩法状态不匹配，已停止")
            if self.condition_visible(step["expect"]):
                raise RuntimeError("目标提示已存在，无法确认本次气球结果")
            if not run(self.auto, self.checkpoint,
                       lambda: self.condition_visible(step["expect"]),
                       timeout=step["timeout"], max_attempts=step["max_attempts"], evidence=evidence):
                raise RuntimeError("金气球未确认成功，已停止；发射次数不计为收集成功")
            evidence["hit_confirmed"] = evidence["expect_kind"] == "hit"
            evidence["reward_confirmed"] = evidence["expect_kind"] == "reward"
            return evidence
        elif kind == "press":
            self.require_world()
            if self.auto.press_key(step["key"], step["seconds"]) is False:
                raise RuntimeError(f"交互按键失败：{step['key']}")
            return scan_after_step()
        elif kind == "fight":
            # Fhoe-Rail 路线以游戏自动战斗为前提；障碍物步骤则点击一次清除。
            self.require_world()
            if step.get("mode") == "obstacle":
                if self.auto.press_mouse(step["seconds"]) is False:
                    raise RuntimeError("清除路线障碍物失败")
            else:
                if self.auto.press_mouse(.1) is False:
                    raise RuntimeError("进入战斗失败")
                started = time.monotonic()
                entry_deadline = started + max(8.0, step["seconds"])
                deadline = started + max(90.0, step["seconds"])
                entered_battle = False
                auto_enabled = False
                while time.monotonic() < deadline:
                    self.wait(.5)
                    in_main = self.screen.check_screen("main")
                    if not entered_battle:
                        entered_battle = not in_main
                        # 已清过怪的地图仍可继续寻宝，不要求每个战斗点都触发战斗。
                        if in_main and time.monotonic() >= entry_deadline:
                            break
                    elif in_main:
                        break
                    # 战斗界面出现后再检查左下角自动战斗按钮。
                    if entered_battle and not auto_enabled and self.auto.find_element(
                            "./assets/images/share/base/not_auto.png", "image", 0.9,
                            crop=(0.0, 903 / 1080, 144 / 1920, 120 / 1080)):
                        if self.auto.press_key("v") is False:
                            raise RuntimeError("开启自动战斗失败")
                        auto_enabled = True
                else:
                    raise RuntimeError("战斗路线等待超时")
            return scan_after_step()
        elif kind == "use_sensor":
            status = self.use_treasure_sensor()
            if status != "used":
                raise RuntimeError({
                    "not_found": "背包中未找到感应力学探测棒或能量传感器",
                    "unconfirmed": "寻宝仪器使用失败，未确认弹窗操作",
                }[status])
            return None
        elif kind == "lift":
            self.require_world()
            text = {"up": "上升", "down": "下降"}[step["direction"]]
            prompt = self.auto.find_element(text, "text", include=False, crop=self.INTERACTION_CROP)
            if not prompt:
                raise RuntimeError(f"未找到升降台交互：{text}")
            if self._click_prompt(prompt) is False:
                raise RuntimeError(f"升降台交互失败：{text}")
        elif kind == "screen":
            self._navigation_screen(step["target"])
        elif kind == "click_image":
            bounds = self._find_map_image(step)
            if not bounds:
                if step.get("optional"):
                    return None
                raise RuntimeError(f"准备步骤未找到目标：{step['image']}")
            (left, top), (right, bottom) = bounds
            point = step.get("point", (.5, .5))
            x = min(int(left + (right - left) * point[0]), right - 1)
            y = min(int(top + (bottom - top) * point[1]), bottom - 1)
            for _ in range(step.get("clicks", 1)):
                if self.auto.mouse_click(x + step.get("click_offset", [0, 0])[0],
                                         y + step.get("click_offset", [0, 0])[1]) is False:
                    raise RuntimeError(f"准备步骤点击失败：{step['image']}")
        elif kind == "drag":
            if self.auto.drag_mouse(step["start"], step["end"], step["seconds"]) is False:
                raise RuntimeError("准备步骤拖动失败")
        else:
            raise ValueError(f"不支持的路线步骤：{kind}")

    def _find_map_image(self, step):
        threshold = step.get("threshold", 0.9)
        bounds = self.auto.find_element(step["image"], "image", threshold, crop=step["crop"])
        if bounds or not step.get("search_map"):
            return bounds
        # 与 Fhoe-Rail 的 16:9 星轨航图扫描方向一致：先应用显式偏移，再逐轴扫描。
        directions = {
            "down": ((250, 900), (250, 300)),
            "left": ((250, 900), (850, 900)),
            "up": ((1330, 200), (1330, 800)),
            "right": ((1330, 200), (730, 200)),
        }
        offset = step.get("drag_offset") or [0, 0, 0, 0]
        for name, count in zip(("left", "up", "right", "down"), offset):
            for _ in range(int(count)):
                self.auto.drag_mouse(
                    tuple(v / d for v, d in zip(directions[name][0], (1920, 1080))),
                    tuple(v / d for v, d in zip(directions[name][1], (1920, 1080))),
                    .4,
                )
                self.wait(.4)
        if step.get("scene"):
            scene_directions = {
                "down": ((1700, 900), (1700, 300)),
                "up": ((1700, 300), (1700, 900)),
            }
            for _ in range(3):
                bounds = self.auto.find_element(step["image"], "image", threshold, crop=step["crop"])
                if bounds:
                    return bounds
                for start, end in scene_directions.values():
                    self.auto.drag_mouse(
                        tuple(v / d for v, d in zip(start, (1920, 1080))),
                        tuple(v / d for v, d in zip(end, (1920, 1080))),
                        .4,
                    )
                    self.wait(.4)
        names = ("left", "right") if step.get("map_directions") == "horizontal" else (
            "down", "left", "up", "right"
        )
        for name in names:
            start, end = directions[name]
            for _ in range(3):
                bounds = self.auto.find_element(step["image"], "image", threshold, crop=step["crop"])
                if bounds:
                    return bounds
                if self.auto.drag_mouse(
                    tuple(v / d for v, d in zip(start, (1920, 1080))),
                    tuple(v / d for v, d in zip(end, (1920, 1080))),
                    .4,
                ) is False:
                    return None
                # 拖图有惯性，等待画面稳定后再识别和点击锚点。
                self.wait(.4)
        return self.auto.find_element(step["image"], "image", threshold, crop=step["crop"])

    def chest_prompt(self, world_frame=False):
        if not world_frame:
            return self.auto.find_element(
                self.chest_text, "text", include=False, crop=self.INTERACTION_CROP,
            )
        # require_world 已取得最新全幅画面；同一轮检查只裁剪一次，不再截屏。
        frame, position = self.auto.screenshot, self.auto.screenshot_pos
        x, y, width, height = self.INTERACTION_CROP
        left, top = int(frame.width * x), int(frame.height * y)
        width, height = int(frame.width * width), int(frame.height * height)
        scale = self.auto.screenshot_scale_factor
        try:
            self.auto.screenshot = frame.crop((left, top, left + width, top + height))
            self.auto.screenshot_pos = (position[0] + int(left / scale),
                                        position[1] + int(top / scale), width, height)
            return self.auto.find_element(
                self.chest_text, "text", include=False, take_screenshot=False,
            )
        finally:
            # 后续界面匹配继续看到全幅画面与原坐标，不泄漏局部截图状态。
            self.auto.screenshot, self.auto.screenshot_pos = frame, position

    def _click_prompt(self, position):
        (left, top), (right, bottom) = position
        return self.auto.input_handler.mouse_click_with_key(
            int((left + right) / 2), int((top + bottom) / 2), "alt",
        )

    def reward_visible(self, reward_template):
        if reward_template:
            return self.matches(reward_template)
        return bool(self.auto.find_element(
            "星琼", "text", include=True, crop=(0, 0.15, 0.5, 0.7),
        ))

    def open_chest(self, reward_template=None):
        self.require_world()
        if not self.chest_prompt(world_frame=True):
            return "not_found"
        # 等上一箱的奖励提示消失，再等待本次交互产生的新提示。
        for _ in range(32):
            if not self.reward_visible(reward_template):
                break
            self.wait(0.25)
        else:
            return "unconfirmed"
        # 先完成 OCR，再短暂按 Alt 点击目标，持键期间不进入截图/OCR 卡点。
        self.checkpoint()
        prompt = self.chest_prompt()
        if not prompt:
            return "not_found"
        if self._click_prompt(prompt) is False:
            return "unconfirmed"
        saw_reward = False
        for _ in range(32):
            self.wait(0.25)
            saw_reward = self.reward_visible(reward_template) or saw_reward
            if saw_reward and not self.chest_prompt() and self.screen.check_screen("main"):
                return "opened"
        return "unconfirmed"
