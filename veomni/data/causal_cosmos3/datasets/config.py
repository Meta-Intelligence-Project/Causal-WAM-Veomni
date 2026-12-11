"""Expand sampling-group YAML references into the existing source configuration."""

import math
from pathlib import Path

import yaml


def _read_yaml(path):
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Dataset config must be a mapping: {path}")
    return config


def _check_names(items, label):
    names = [item["name"] for item in items]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError(f"{label} must have unique, nonempty string names")


def validate_sampling_groups(config):
    """Check expanded group membership, allowing split outputs to omit sources."""
    groups = config["sampling_groups"]
    _check_names(groups, "Sampling groups")
    if any("datasets" in group for group in groups):
        raise ValueError("Expand sampling_groups references with load_dataset_config before building datasets")
    if config.get("sampling", "sample_uniform") == "source_weighted":
        weights = [group["weight"] for group in groups]
        if (
            any(type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0 for weight in weights)
            or not 0 < sum(weights) < math.inf
        ):
            raise ValueError("Sampling group weights must be finite, nonnegative and have positive finite sum")
    _check_names(config["sources"], "Expanded sources")
    names = {group["name"] for group in groups}
    for source in config["sources"]:
        if source.get("sampling_group") not in names:
            raise ValueError(f"Unknown sampling_group for source {source['name']}: {source.get('sampling_group')}")


def load_dataset_config(path):
    """Load legacy sources, group references, or an already expanded snapshot.

    Only child ``sources`` are imported. Sampling/validation and other top-level
    options belong to the parent. Reference paths are relative to their YAML;
    existing source path semantics are unchanged. Expanded snapshots contain
    group name/weight pairs plus flat sources carrying their group/provenance.
    """
    path = Path(path)
    config = _read_yaml(path)
    if "sampling_groups" not in config:
        return config
    # 如果使用了sampling_groups, 则每个数据集会单独配置一个xxx.yaml
    # 需要逐个解析出来，然后使用相同的初始化流程进行
    groups = config["sampling_groups"]
    if any("datasets" in group for group in groups):
        if "sources" in config or any("datasets" not in group for group in groups):
            raise ValueError("Do not mix sampling-group references with expanded sources/groups")
        sources, expanded_groups = [], []
        for group in groups:
            _check_names(group["datasets"], f"Datasets in {group['name']}")
            expanded_groups.append({key: group[key] for key in ("name", "weight") if key in group})
            for dataset in group["datasets"]:
                child_path = (path.parent / dataset["config"]).resolve()
                child = _read_yaml(child_path)
                if "sampling_groups" in child:
                    raise ValueError(f"Referenced dataset must use the existing sources format: {child_path}")
                _check_names(child["sources"], f"Sources in {child_path}")
                for source in child["sources"]:
                    source = source.copy()
                    original_name = source["name"]
                    source.update(
                        name=f"{group['name']}/{dataset['name']}/{original_name}",
                        sampling_group=group["name"],
                        dataset_name=dataset["name"],
                        original_name=original_name,
                    )
                    sources.append(source)
        config["sources"] = sources
        config["sampling_groups"] = expanded_groups
    validate_sampling_groups(config)
    return config
