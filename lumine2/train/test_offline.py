"""CPU smoke tests. No game, network, GPU or model download."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from colab_train_hsr_lora import HsrWindowDataset, format_action_text, is_empty_action_text
from merge_hsr_lora_inplace import merge_checkpoint


def test_example():
    root = Path(__file__).resolve().parents[1] / "examples"
    windows = HsrWindowDataset(root / "train.jsonl", root, 16, 8)
    assert len(windows) == 1
    assert [is_empty_action_text(format_action_text(row)) for row in windows[0].rows] == [False, True]


def test_merge(tmp_path):
    base, adapter, out = [tmp_path / name for name in ("base", "adapter", "out")]
    base.mkdir()
    adapter.mkdir()
    mtp = torch.tensor([1, 2], dtype=torch.bfloat16)
    save_file({"layer.weight": torch.eye(2), "mtp.test": mtp}, base / "model.safetensors")
    (base / "config.json").write_text("{}")
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 2}))
    save_file({
        "base_model.model.layer.lora_A.weight": torch.tensor([[1., 2.]]),
        "base_model.model.layer.lora_B.weight": torch.tensor([[3.], [4.]]),
    }, adapter / "adapter_model.safetensors")
    report = merge_checkpoint(base, adapter, out)
    actual = load_file(out / "model.safetensors")
    assert torch.equal(actual["layer.weight"], torch.tensor([[7., 12.], [8., 17.]]))
    assert actual["mtp.test"].view(torch.uint8).numpy().tobytes() == mtp.view(torch.uint8).numpy().tobytes()
    assert report["mtp_tensors_byte_verified"] == 1
    assert (out / "config.json").read_text() == "{}"
