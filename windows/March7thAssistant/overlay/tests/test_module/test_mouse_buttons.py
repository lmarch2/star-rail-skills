"""左右键与中断释放测试；全部输入使用替身。"""
from unittest.mock import Mock

import pytest

from module.automation import cdp_input, local_input
from module.automation.background_input import BackgroundInput
from module.automation.windows_input import WindowsInputApi


@pytest.mark.parametrize('button', ['left', 'right'])
@pytest.mark.parametrize('interrupted', [False, True])
def test_local_press_releases_selected_button(monkeypatch, button, interrupted):
    gui = Mock()
    monkeypatch.setattr(local_input, 'pyautogui', gui)
    clock = Mock()
    monkeypatch.setattr(local_input, 'time', clock)
    handler = local_input.LocalInput(Mock())
    if interrupted:
        clock.sleep.side_effect = RuntimeError('interrupted')
        with pytest.raises(RuntimeError, match='interrupted'):
            handler.press_mouse(.02, button=button)
    else:
        # 不传 button 仍保留左键行为。
        assert handler.press_mouse(.02, **({'button': button} if button != 'left' else {}))
    gui.mouseDown.assert_called_once_with(button=button, _pause=button == 'left')
    gui.mouseUp.assert_called_once_with(button=button, _pause=button == 'left')


@pytest.mark.parametrize('button,mask', [('left', 1), ('right', 2)])
@pytest.mark.parametrize('interrupted', [False, True])
def test_cdp_press_releases_selected_button(monkeypatch, button, mask, interrupted):
    cloud = Mock()
    clock = Mock()
    monkeypatch.setattr(cdp_input, 'time', clock)
    handler = cdp_input.CdpInput(cloud, Mock())
    if interrupted:
        clock.sleep.side_effect = RuntimeError('interrupted')
        with pytest.raises(RuntimeError, match='interrupted'):
            handler.press_mouse(.02, button=button)
    else:
        assert handler.press_mouse(.02, **({'button': button} if button != 'left' else {}))
    events = [call.args[1] for call in cloud.execute_cdp_cmd.call_args_list]
    assert [(event['type'], event['button'], event['buttons']) for event in events] == [
        ('mousePressed', button, mask), ('mouseReleased', button, 0),
    ]


def test_invalid_button_sends_no_input(monkeypatch):
    gui, cloud = Mock(), Mock()
    monkeypatch.setattr(local_input, 'pyautogui', gui)
    for handler in (local_input.LocalInput(Mock()), cdp_input.CdpInput(cloud, Mock())):
        with pytest.raises(ValueError, match='不支持的鼠标按键'):
            handler.press_mouse(button='middle')
    assert not gui.mock_calls and not cloud.mock_calls


@pytest.mark.parametrize('deadline,expected', [(1.0, False), (2.0, True)])
def test_mouse_deadline_checked_before_input(monkeypatch, deadline, expected):
    gui, cloud = Mock(), Mock()
    monkeypatch.setattr(local_input, 'pyautogui', gui)
    clock = Mock()
    clock.perf_counter.return_value = 1.0
    monkeypatch.setattr(local_input, 'time', clock)
    monkeypatch.setattr(cdp_input, 'time', clock)
    for handler in (local_input.LocalInput(Mock()), cdp_input.CdpInput(cloud, Mock())):
        assert handler.press_mouse(.02, button='right', deadline=deadline, pause=False) is expected
    assert bool(gui.mock_calls) is expected
    assert bool(cloud.mock_calls) is expected


def test_local_fast_left_press_skips_implicit_pause(monkeypatch):
    gui = Mock()
    monkeypatch.setattr(local_input, 'pyautogui', gui)
    monkeypatch.setattr(local_input, 'time', Mock())
    assert local_input.LocalInput(Mock()).press_mouse(.02, pause=False)
    gui.mouseDown.assert_called_once_with(button='left', _pause=False)
    gui.mouseUp.assert_called_once_with(button='left', _pause=False)


@pytest.mark.parametrize('pause', [None, False])
def test_local_key_pause_defaults_are_preserved_and_can_be_disabled(monkeypatch, pause):
    gui = Mock()
    monkeypatch.setattr(local_input, 'pyautogui', gui)
    handler = local_input.LocalInput(Mock())
    kwargs = {} if pause is None else {'pause': pause}
    handler.press_key_down('w', **kwargs)
    handler.press_key_up('w', **kwargs)
    expected = True if pause is None else pause
    gui.keyDown.assert_called_once_with('w', _pause=expected)
    gui.keyUp.assert_called_once_with('w', _pause=expected)


def test_relative_camera_move_uses_native_move_flag_not_absolute_cursor(monkeypatch):
    from module.automation import windows_input

    native = Mock()
    monkeypatch.setattr(windows_input.ctypes, 'windll', native)
    WindowsInputApi.move_relative(-7, 4)
    native.user32.mouse_event.assert_called_once_with(1, -7, 4, 0, 0)
    native.user32.SetCursorPos.assert_not_called()


def test_local_camera_move_preserves_total_delta_and_checks_each_twenty_ms_segment(monkeypatch):
    native, pause, clock = Mock(), Mock(), Mock()
    monkeypatch.setattr(local_input.WindowsInputApi, 'move_relative', native)
    monkeypatch.setattr(local_input, 'pause_ctl', pause)
    monkeypatch.setattr(local_input, 'time', clock)
    monkeypatch.setattr(local_input.LocalInput, 'supports_camera_move', True)
    handler = local_input.LocalInput(Mock())
    assert handler.supports_camera_move
    assert handler.camera_move(101, -23, steps=4)
    assert sum(call.args[0] for call in native.call_args_list) == 101
    assert sum(call.args[1] for call in native.call_args_list) == -23
    assert pause.checkpoint.call_count == 4
    assert all(call.args == (.02,) for call in clock.sleep.call_args_list)


def test_local_camera_stop_during_segment_prevents_remaining_relative_input(monkeypatch):
    from utils.pause import RunStopRequested

    native, pause = Mock(), Mock()
    pause.checkpoint.side_effect = [None, RunStopRequested()]
    monkeypatch.setattr(local_input.WindowsInputApi, 'move_relative', native)
    monkeypatch.setattr(local_input, 'pause_ctl', pause)
    monkeypatch.setattr(local_input, 'time', Mock())
    monkeypatch.setattr(local_input.LocalInput, 'supports_camera_move', True)
    with pytest.raises(RunStopRequested):
        local_input.LocalInput(Mock()).camera_move(100, 0, steps=10)
    native.assert_called_once_with(10, 0)


def test_background_and_cdp_do_not_claim_relative_camera_support():
    cloud = Mock()
    for handler in (object.__new__(BackgroundInput), cdp_input.CdpInput(cloud, Mock())):
        assert not handler.supports_camera_move
        assert handler.camera_move(100, 0) is False
    cloud.execute_cdp_cmd.assert_not_called()
