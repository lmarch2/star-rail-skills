import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, call
import hsr_local_autopilot as app


class BurstTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.log = Path(temp.name) / 'metrics.jsonl'
        self.image = Path(temp.name) / 'screen.jpg'
        app.Image.new('RGB', (96,54), 'gray').save(self.image)
        self.frame = dict(image=str(self.image), canvas=[1920, 1080], texts=['继续'],
                          records=[dict(txt='继续', box=[[1200, 400], [1392, 508]])])
        self.send = self.enterContext(patch.object(app, 'request', return_value=self.frame))
        self.route = self.enterContext(patch.object(app, 'route'))
        self.pick = self.enterContext(patch.object(app, 'pick_ui'))
        self.sleep = self.enterContext(patch.object(app.time, 'sleep'))
        self.pick.return_value = dict(selected_id='r1', confidence=.8, escalate_to_vlm=False)

    def burst(self, regime, ticks=1, confidence=.9, escalate=False, **kwargs):
        self.route.return_value = dict(regime=regime, confidence=confidence, escalate_to_vlm=escalate)
        return app.run_burst('session', metrics=self.log, max_ticks=ticks, **kwargs)

    def batches(self):
        return [c.kwargs['actions'] for c in self.send.call_args_list if 'actions' in c.kwargs]

    def test_battle(self):
        result = self.burst('battle', 2, auto_battle_key='v')
        self.assertEqual(self.batches(), [[dict(action='key', key='v')]])
        self.assertEqual(self.sleep.call_args_list, [call(5), call(5)])
        self.assertEqual(result['local_battle_ticks'], 2)
        self.assertEqual(self.send.call_args_list[1].kwargs['action'], 'claim')
        self.assertEqual(self.send.call_args.kwargs['action'], 'release')

    def test_wait_loading(self):
        for color in ('black', 'white'):
            app.Image.new('RGB', (96,54), color).save(self.image)
            result = self.burst('dialogue', 3)
            self.assertEqual(result['stop_reason'], 'max_ticks')
            self.assertEqual(result['metrics'][0]['regime'], 'loading')
        self.route.assert_not_called()
        self.burst('loading')
        self.assertEqual(self.sleep.call_args_list, [call(1.5)]*7)
        self.assertFalse(self.batches())

    def test_team(self):
        self.assertEqual(self.burst('team_setup')['stop_reason'], 'team_setup_handover')
        self.pick.assert_not_called()
        self.assertFalse(self.batches())

    def test_background(self):
        boxes = [dict(text=t, bbox_norm1000=box) for t, box in [
            ('图', [612,430,638,457]), ('M2', [634,431,658,455]),
            ('店主', [550,420,605,450]), ('头顶名字', [700,220,800,250]),
            ('继续', [708,606,774,642]), ('返航', [709,682,788,716])]]
        for single in (True, False):
            self.assertEqual(app.options(boxes, single), boxes[-2:])

    def test_no_effect(self):
        self.frame['records'] += [dict(txt='继续', box=[[1222,422],[1414,530]]),
                                  dict(txt='追踪', box=[[600,400],[792,508]])]
        self.pick.side_effect = [dict(selected_id=k, confidence=.99, escalate_to_vlm=False)
                                 for k in ('r1','r3')]
        result = self.burst('ui_menu', 4, goal='继续')
        self.assertEqual(result['stop_reason'], 'repeat_click_no_effect')
        self.assertEqual([b['id'] for b in self.pick.call_args.args[2]], ['r3'])
        self.assertEqual(len(self.batches()), 2)

    def test_only_blocked(self):
        result = self.burst('ui_menu', 3, goal='继续')
        self.assertEqual(result['stop_reason'], 'repeat_click_no_effect')
        self.pick.assert_called_once()
        self.assertEqual(len(self.batches()), 1)

    def test_changed(self):
        self.send.side_effect = [self.frame, dict(self.frame, texts=['下一页'])]
        self.burst('ui_menu', 2, goal='继续', dry_run=True)
        self.assertEqual(self.pick.call_count, 2)

    def test_dialogue(self):
        result = self.burst('dialogue')
        self.assertEqual([a['key'] for a in self.batches()[0]], ['space']*6)
        self.assertEqual(result['local_dialogue_ticks'], 1)

    def test_dialogue_option(self):
        self.burst('dialogue', dialogue_pick=True)
        self.assertEqual(self.batches()[0][0]['action'], 'click')

    def test_menu(self):
        self.burst('ui_menu', goal='继续', confidence=.65)
        self.assertEqual(self.pick.call_args.args[2][0]['bbox_norm1000'], [625,370,725,470])
        self.assertEqual(self.batches(), [[dict(action='click', point=[1296,454])]])

    def test_refuse(self):
        for key, score in [('none', .99), ('r1', .5), ('bad', .99)]:
            self.pick.return_value.update(selected_id=key, confidence=score)
            self.assertEqual(self.burst('ui_menu', goal='继续')['stop_reason'], 'escalate_pick_ui')
        self.assertFalse(self.batches())

    def test_handover(self):
        for regime, score, flag, reason in [
                ('nav_3d', .9, False, 'nav_3d_handover'),
                ('ui_menu', .9, False, 'ui_menu_need_goal'),
                ('battle', .64, False, 'escalate_low_confidence_or_puzzle'),
                ('special_puzzle', .99, False, 'escalate_low_confidence_or_puzzle'),
                ('dialogue', .99, True, 'escalate_low_confidence_or_puzzle')]:
            result = self.burst(regime, confidence=score, escalate=flag)
            self.assertEqual(result['stop_reason'], reason)
            self.assertEqual(result['texts'], ['继续'])
        self.assertFalse(self.batches())

    def test_stale(self):
        result = self.burst('dialogue', 20)
        self.assertEqual((result['ticks'], result['stop_reason']), (3, 'stale_stuck'))
        self.assertEqual(len(self.batches()), 2)

    def test_dry_log(self):
        for regime in ['battle', 'dialogue', 'ui_menu']:
            self.burst(regime, dry_run=True, goal='继续')
        self.assertEqual([c.kwargs['action'] for c in self.send.call_args_list], ['snapshot']*3)
        self.sleep.assert_not_called()
        rows = list(map(json.loads, self.log.read_text(encoding='utf-8').splitlines()))
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertTrue(set('observe_ocr_ms vlx_route_ms vlx_pick_ms action_ms total_tick_ms regime confidence handled_locally escalated stop_reason'.split()) <= row.keys())
            self.assertFalse(row['handled_locally'])
            self.assertEqual(row['action_ms'], 0)


if __name__ == '__main__':
    unittest.main()
