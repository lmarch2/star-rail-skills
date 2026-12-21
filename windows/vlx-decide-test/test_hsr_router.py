import unittest
import tempfile
from pathlib import Path
from PIL import Image
from unittest.mock import Mock, patch

import vlx_server as server
from hsr_router_client import to_candidates, filter_candidates


class RouterTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.frame = str(Path(folder.name) / 'fixture.jpg')
        Image.new('RGB', (320, 180)).save(self.frame)

    def test_handlers(self):
        model = Mock()
        for key, handler in [('loading','wait_loading'), ('team_setup','team_setup_handover')]:
            model.decide.return_value = dict(route=dict(choice=key, probabilities={key:.95}))
            with patch.object(server,'runtime',model,create=True), patch.object(server,'route',{},create=True):
                result = server.decide('/v1/hsr/route',dict(image=self.frame))
            self.assertEqual(result['suggested_handler'],handler)

    def test_candidates(self):
        boxes = [dict(text='噪',bbox_norm1000=[1,1,3,5]),
                 dict(text='说明'*20,bbox_norm1000=[0,50,800,90]),
                 dict(text='追踪',bbox_norm1000=[100,100,200,140]),
                 dict(text='开始追踪',bbox_norm1000=[102,100,202,140])]
        self.assertEqual(filter_candidates(boxes,'开始追踪'), boxes[-1:])
        extra = [dict(text=str(y),bbox_norm1000=[10,y,80,y+20]) for y in range(200,900,30)]
        kept = filter_candidates(extra+boxes,'开始追踪')
        self.assertEqual(len(kept),14)
        self.assertIn(boxes[-1],kept)

    def test_threshold(self):
        for confidence in (.64, .65):
            answer = dict(choice='nav_3d', probabilities={'nav_3d': confidence})
            self.assertEqual(server.gate(answer, .65)['escalate_to_vlm'], confidence < .65)

    def test_forced_escalation(self):
        for key in ('special_puzzle', 'none'):
            answer = dict(choice=key, probabilities={key: .98})
            self.assertTrue(server.gate(answer, .65, pick=key == 'none')['escalate_to_vlm'])

    def test_event_coordinates(self):
        records = [dict(txt='label', box=[[192, 108], [384, 108], [384, 216], [192, 216]])]
        event = dict(records=records, canvas=[1920, 1080])
        boxes = to_candidates(event, (960, 540))
        self.assertEqual(boxes, to_candidates(records, (960, 540), event['canvas']))
        self.assertEqual(boxes[0]['center_px'], [144, 81])
        self.assertEqual(boxes[0]['bbox_norm1000'], [100, 100, 200, 200])

    def test_opposite(self):
        self.assertTrue(server.opposite_action('①停止播放', '点击播放'))
        self.assertFalse(server.opposite_action('停止播放', '点击停止播放'))
        self.assertFalse(server.opposite_action('取消', '点击取消'))

    def test_abstain(self):
        model = Mock()
        model.decide.return_value = dict(pick=dict(choice='a', probabilities=dict(a=.55, none=.45)))
        body = dict(image=self.frame, instruction='test',
                    candidates=[dict(id='a', text='label', bbox_norm1000=[100, 100, 200, 200])])
        with patch.object(server, 'runtime', model, create=True):
            result = server.decide('/v1/hsr/pick_ui', body)
        self.assertIsNone(result['selected_candidate'])
        self.assertEqual(result['selected_id'], 'none')
        self.assertEqual(result['escalate_reason'], 'low_confidence')
        model.decide.assert_called_once()


if __name__ == '__main__':
    unittest.main()
