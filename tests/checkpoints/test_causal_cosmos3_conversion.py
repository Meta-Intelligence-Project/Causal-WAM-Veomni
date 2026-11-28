"""Legacy Cosmos parameter mapping for the standalone checkpoint conversion tool."""

import json

import pytest

from scripts.causal_cosmos3.convert_inference_checkpoint import cosmos_parameter_name
from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.checkpoint.convert import parse_fqn_to_index_mapping_from_json


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.mark.parametrize(
    "source,dest",
    [
        ("net.state2llm.weight", "state_proj_in.weight"),
        ("net.language_model.model.layers.0.self_attn.q_proj_moe_gen.weight", "layers.0.self_attn.add_q_proj.weight"),
        ("net.language_model.model.layers.0.self_attn.q_proj.weight", "layers.0.self_attn.to_q.weight"),
        ("net.time_embedder.mlp.2.bias", "time_embedder.linear_2.bias"),
    ],
)
def test_cosmos_mapping_is_explicit(source, dest):
    assert cosmos_parameter_name(source) == dest


@pytest.mark.parametrize(
    "filename_pattern", ["model-{index:05d}.safetensors", "model-{index:05d}-of-00027.safetensors"]
)
def test_converted_checkpoint_index_can_be_parsed(tmp_path, filename_pattern):
    """Training accepts converter shard names while preserving HF shard numbering."""
    expected = {"action_proj_in.weight": 1, "action_proj_in.bias": 1, "state_proj_in.weight": 27}
    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps({"weight_map": {name: filename_pattern.format(index=index) for name, index in expected.items()}})
    )

    assert parse_fqn_to_index_mapping_from_json(str(index_path)) == expected
