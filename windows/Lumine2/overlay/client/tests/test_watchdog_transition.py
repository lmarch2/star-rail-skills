import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import run_with_watchdog as watchdog


class TransitionTest(unittest.TestCase):
    def test_recovery_returns_three(self):
        normal = np.tile(np.arange(160, dtype=np.uint8), (90, 1))
        black = np.zeros_like(normal)
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "steps.jsonl"
            saved = Path(directory) / "last.jpg"

            def launch(*args, **kwargs):
                with log.open("w") as stream:
                    for frame in (normal, black, black, normal):
                        jpeg = cv2.imencode(".jpg", frame)[1].tobytes()
                        row = dict(processed_frame=base64.b64encode(jpeg).decode(), action_string=[])
                        print(json.dumps(row), file=stream)
                return process

            with patch.object(watchdog.subprocess, "Popen", side_effect=launch), patch.object(
                watchdog, "release_inputs"
            ) as release, patch.object(watchdog, "LAST_FRAME", saved), patch("builtins.print", wraps=print) as output:
                from unittest.mock import Mock
                process = Mock()
                process.poll.side_effect = [None, None, None, 0]
                self.assertEqual(watchdog.main(["--", "--execution-data-path", str(log)]), 3)
                result = json.loads(output.call_args.args[1])
                self.assertEqual((result["reason"], result["steps"]), ("scene_transition", 4))
                self.assertEqual(saved.read_bytes(), cv2.imencode(".jpg", normal)[1].tobytes())
                release.assert_called_once()

    def test_instruction_log_and_error_release(self):
        from unittest.mock import Mock
        instruction = "走近前台"
        encoded = base64.b64encode(instruction.encode()).decode()
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            def launch(command, **kwargs):
                self.assertIn(instruction, command)
                self.assertEqual(kwargs["env"]["PYTHONIOENCODING"], "utf-8")
                print(instruction, file=kwargs["stdout"], flush=True)
                return Mock(returncode=1)
            with patch.object(watchdog.subprocess, "Popen", side_effect=launch), patch.object(watchdog, "release_inputs") as release:
                self.assertEqual(watchdog.main(["--instruction-b64", encoded, "--log-path", str(log)]), 1)
                release.assert_called_once()
            line, result = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(line, instruction)
            self.assertEqual(json.loads(result.split(" ", 1)[1])["instruction"], instruction)

    def test_corrupt_instruction(self):
        for bad in ("替换�", "乱码ɫ"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit) as error:
                watchdog.main(["--instruction-b64", base64.b64encode(bad.encode()).decode()])
            self.assertEqual(error.exception.code, 1)
