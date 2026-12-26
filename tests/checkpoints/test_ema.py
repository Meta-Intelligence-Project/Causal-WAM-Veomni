"""EMA optimizer-step semantics, resume compatibility and complete HF exports."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.checkpoint import dcp_checkpointer as checkpointer
from veomni.checkpoint.hf_export import export_dcp_to_hf
from veomni.optim.ema import EMAConfig, ModelEMA


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_standard_ema_in_place(dtype):
    model = torch.nn.Linear(2, 2, bias=False, dtype=dtype)
    with torch.no_grad():
        model.weight.fill_(1)
    ema = ModelEMA(model, EMAConfig(enable=True))
    shadow = ema.shadow["weight"]
    assert shadow.dtype == torch.float32
    storage = shadow.data_ptr()
    expected = torch.ones_like(shadow)
    for value in (3, -2, 5):
        with torch.no_grad():
            model.weight.fill_(value)
        ema.update()
        expected = 0.999 * expected + 0.001 * value
        assert ema.shadow["weight"].data_ptr() == storage
        torch.testing.assert_close(shadow, expected)


def test_power_ema():
    model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    ema = ModelEMA(model, EMAConfig(enable=True, type="power"))
    shadow = ema.shadow["weight"]
    assert shadow.dtype == torch.float32
    with torch.no_grad():
        model.weight.fill_(1)
        ema.update()
        torch.testing.assert_close(shadow, torch.ones_like(shadow))
        model.weight.fill_(3)
        ema.update()
    beta = 0.5**ema.exponent
    torch.testing.assert_close(shadow, torch.full_like(shadow, beta + (1 - beta) * 3))
    assert ema.num_updates == 2


@pytest.mark.parametrize("save_ema", [True, False])
def test_ema_resume_and_sharded_export(tmp_path, monkeypatch, save_ema):
    monkeypatch.setattr(checkpointer, "synchronize", lambda: None)
    monkeypatch.setattr(checkpointer, "empty_cache", lambda: None)
    model = torch.nn.Linear(3, 2)
    model.bias.requires_grad_(False)
    ema = ModelEMA(model, EMAConfig(enable=True, type="constant", decay=0.75))
    assert set(ema.shadow) == {"weight"}
    initial = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(4)
        model.bias.fill_(9)
    ema.update()
    expected = initial + 1
    torch.testing.assert_close(ema.shadow["weight"], expected)
    path = str(tmp_path / "step")
    weights = tmp_path / "step/model/ckpt"
    ps = SimpleNamespace(dp_mode="fsdp2")
    state = {"model": model, "extra_state": {}}
    if save_ema:
        state["ema"] = ema
    checkpointer.DistributedCheckpointer.save(path, state, save_async=False, parallel_state=ps)
    restored = torch.nn.Linear(3, 2)
    restored.bias.requires_grad_(False)
    new_ema = ModelEMA(restored, ema.config)
    checkpointer.DistributedCheckpointer.load(path, {"model": restored, "ema": new_ema}, parallel_state=ps)
    torch.testing.assert_close(restored.weight, model.weight)
    torch.testing.assert_close(new_ema.shadow["weight"], expected if save_ema else model.weight)
    assert new_ema.num_updates == int(save_ema)
    raw = torch.nn.Linear(3, 2)
    checkpointer.DistributedCheckpointer.load(path, {"model": raw}, parallel_state=ps)
    torch.testing.assert_close(raw.weight, model.weight)
    if not save_ema:
        with pytest.raises(ValueError, match="No complete EMA"):
            export_dcp_to_hf(tmp_path / "missing", weights, use_ema=True)
        return
    for use_ema in (True, False):
        dest = tmp_path / str(use_ema)
        export_dcp_to_hf(dest, weights, save_dtype=None, shard_size=8, use_ema=use_ema)
        assert (dest / "model.safetensors.index.json").exists()
        tensors = {key: value for path in dest.glob("*.safetensors") for key, value in load_file(path).items()}
        assert tensors.keys() == {"bias", "weight"}
        torch.testing.assert_close(tensors["bias"], model.bias)
        torch.testing.assert_close(tensors["weight"], expected if use_ema else model.weight)
    with torch.no_grad():
        restored.weight.add_(2)
        model.weight.add_(2)
    ema.update()
    new_ema.update()
    torch.testing.assert_close(new_ema.shadow["weight"], ema.shadow["weight"])


def test_partial_ema_fails_closed(tmp_path):
    model = torch.nn.Linear(2, 2)
    ema = ModelEMA(model, EMAConfig(enable=True))
    state = ema.state_dict()
    del state["weights"]["bias"]
    weights = tmp_path / "model/ckpt"
    dcp.save({"model": model.state_dict(), "ema": state}, checkpoint_id=weights, no_dist=True)
    with pytest.raises(ValueError, match="Incomplete EMA"):
        checkpointer._get_sharding_plan(weights, use_ema=True)
    with pytest.raises(dcp.CheckpointException) as exc:
        checkpointer.DistributedCheckpointer.load(
            str(tmp_path),
            {"model": model, "ema": ModelEMA(model, ema.config)},
            parallel_state=SimpleNamespace(dp_mode="fsdp2"),
        )
    assert "EMA checkpoint keys differ" in str(exc.value)
