"""Seeded episode partitions from one complete source configuration."""

import copy
import hashlib
import json
import logging
import math
from decimal import ROUND_CEILING, Decimal

import numpy as np

from ..readers.lerobot import ActionColumns, episode_frame_bounds, read_metadata, read_source_fps
from ..transforms.processing import Geometry
from .pipeline import resolve_source_roots, source_read_options


SPLIT_VERSION = "causal-cosmos3-episode-split-v3"
logger = logging.getLogger(__name__)


def _fingerprint(value):
    """Keep split identities independent of validation runtime imports."""
    serialized = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


def _select_validation(episodes, ratio, seed, max_episodes):
    """Select a quota from physical episode identities without consuming RNG."""
    count = (
        min(
            len(episodes) - 1,
            max(1, int((Decimal(str(ratio)) * len(episodes)).to_integral_value(rounding=ROUND_CEILING))),
            max_episodes if max_episodes is not None else len(episodes) - 1,
        )
        if len(episodes) >= 2
        else 0
    )
    ranked = sorted(episodes, key=lambda item: (_fingerprint([SPLIT_VERSION, seed, *item]), item))
    return set(ranked[:count])


def _root_episode_eligibility(config, source, root, *, stage, columns, frame_anchor):
    """Return sorted (eligible, excluded) episode IDs for one resolved root."""
    selection = source_read_options(source, root).get("episodes")
    info, metadata = read_metadata(root)
    spans = np.ones(len(metadata["episode_index"]), dtype=np.int64)
    if frame_anchor:
        geometry = config.get("geometry", {})
        if stage == "action":
            spans[:] = Geometry(**geometry).actions_per_block
        else:
            stride = source_read_options(source, root).get("video_stride", geometry.get("video_stride"))
            strides = np.where(read_source_fps(root, info, metadata) > 16, 2, 1) if stride is None else stride
            spans = strides * geometry.get("temporal_compression", 4) * geometry.get("latent_block_size", 2)
            spans = np.broadcast_to(spans, len(metadata["episode_index"]))
    known = set(map(int, metadata["episode_index"]))
    if selection is not None and (unknown := set(selection) - known):
        raise ValueError(f"Unknown episodes in {root}: {sorted(unknown)}")
    selected = known if selection is None else set(selection)
    eligible, excluded = [], []
    for episode, start, stop, span in zip(
        metadata["episode_index"],
        metadata["dataset_from_index"],
        metadata["dataset_to_index"],
        spans,
        strict=True,
    ):
        episode, length = int(episode), int(stop - start)
        if episode not in selected:
            continue
        first, end = episode_frame_bounds(length, columns=columns)
        available = end - first - 1
        (eligible if available >= span else excluded).append(episode)
    eligible.sort()
    excluded.sort()
    return eligible, excluded


def split_dataset_config(config):
    """Pool each source's (root, episode) pairs before selecting validation.

    Select ceil(ratio * N), capped by max_episodes_per_source when configured
    and by N-1 to retain training data. Sources with one episode stay in training.
    Individual roots may fall entirely on either side. Recompute from metadata
    on every call without payload reads, split persistence or global RNG draws.
    Action applies target offsets; video uses the full episode frame range.
    """
    stage = config.get("stage", "action")
    if stage not in ("action", "video"):
        raise ValueError("stage must be action or video")
    options = config.get("validation", {})
    ratio, seed = options.get("split_ratio"), options.get("seed", 42)
    if type(ratio) not in (int, float) or not 0 < ratio < 1 or not math.isfinite(ratio):
        raise ValueError("validation.split_ratio must be a finite number strictly between 0 and 1")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("validation.seed must be an integer in [0, 2**63)")
    max_episodes = options.get("max_episodes_per_source")
    if max_episodes is not None and (type(max_episodes) is not int or max_episodes < 1):
        raise ValueError("validation.max_episodes_per_source must be a positive integer or null")
    names = [source["name"] for source in config["sources"]]
    if len(set(names)) != len(names):
        raise ValueError("Automatic episode split requires unique source names")
    training, evaluation = copy.deepcopy(config), copy.deepcopy(config)
    evaluation["color_jitter"] = {**(evaluation.get("color_jitter") or {}), "enabled": False}
    if isinstance(evaluation.get("sample"), dict) and "action_prefix" in evaluation["sample"]:
        evaluation["sample"]["action_prefix"] = {**(evaluation["sample"]["action_prefix"] or {}), "enabled": False}
    training["sources"], evaluation["sources"] = [], []
    evaluation.pop("train_episode_fraction", None)
    evaluation["validation"].pop("split_ratio")
    evaluation["validation"].pop("max_episodes_per_source", None)
    records, source_records, seen = [], [], set()
    for source in config["sources"]:
        source = resolve_source_roots(source)
        roots = source["roots"]
        partitions = {"train": {}, "validation": {}}
        root_records = []
        columns = ActionColumns(**source.get("columns", {})) if stage == "action" else None
        frame_anchor = (config.get("candidates", {}) | source.get("candidates", {})).get("mode") == "frame_anchor"
        for root in roots:
            eligible, excluded = _root_episode_eligibility(
                config, source, root, stage=stage, columns=columns, frame_anchor=frame_anchor
            )
            for ep in (*eligible, *excluded):
                identity = (root, ep)
                if identity in seen:
                    raise ValueError(
                        f"Automatic episode split requires unique episodes across sources: {root} episode {ep}"
                    )
                seen.add(identity)
            root_records.append(
                dict(
                    source=source["name"],
                    root=root,
                    eligible_episodes=eligible,
                    excluded_episodes=excluded,
                )
            )
        identities = [(record["root"], ep) for record in root_records for ep in record["eligible_episodes"]]
        selected = _select_validation(identities, ratio, seed, max_episodes)
        for record in root_records:
            root = record["root"]
            record["validation_episodes"] = [ep for ep in record["eligible_episodes"] if (root, ep) in selected]
            record["train_episodes"] = [ep for ep in record["eligible_episodes"] if (root, ep) not in selected]
            if record["train_episodes"]:
                partitions["train"][root] = record["train_episodes"]
            if record["validation_episodes"]:
                partitions["validation"][root] = record["validation_episodes"]
        records.extend(root_records)
        source_records.append(
            dict(
                source=source["name"],
                eligible_count=sum(len(record["eligible_episodes"]) for record in root_records),
                train_count=sum(len(record["train_episodes"]) for record in root_records),
                validation_count=sum(len(record["validation_episodes"]) for record in root_records),
            )
        )
        for name, destination in (("train", training), ("validation", evaluation)):
            if partitions[name]:
                child = copy.deepcopy(source)
                child["roots"] = list(partitions[name])
                child["episodes"] = partitions[name]
                if name == "validation":
                    child.pop("train_episode_fraction", None)
                if "read" in child:
                    child["read"].pop("episodes", None)
                destination["sources"].append(child)
    if not evaluation["sources"]:
        raise ValueError("Automatic validation requires at least one source with two eligible episodes")
    manifest = dict(
        version=SPLIT_VERSION,
        seed=seed,
        split_ratio=ratio,
        max_episodes_per_source=max_episodes,
        stratify="source",
        sources=sorted(source_records, key=lambda record: record["source"]),
        roots=sorted(records, key=lambda record: (record["root"], record["source"])),
        train_count=sum(len(record["train_episodes"]) for record in records),
        validation_count=sum(len(record["validation_episodes"]) for record in records),
    )
    manifest["split_id"] = _fingerprint(manifest)
    return training, evaluation, manifest


def _validate_train_episode_fraction(fraction, *, label="train_episode_fraction"):
    if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError(f"{label} must be a finite number in (0, 1]")
    return fraction


def sample_training_episodes(config, *, seed):
    """Select a fixed fraction of eligible training episodes independently per root.

    Call after the optional validation split, on the training configuration only.
    Each source may set ``train_episode_fraction`` independently, overriding an
    optional top-level ``train_episode_fraction`` default (1.0 when omitted).
    Membership depends on seed/root/episode, never rank, worker or epoch. Keep at
    least one eligible episode per root; metadata reads never load payloads.
    """
    default_fraction = (
        _validate_train_episode_fraction(config["train_episode_fraction"])
        if "train_episode_fraction" in config
        else 1.0
    )
    sources = config.get("sources", [])
    fractions = []
    for source in sources:
        if "train_episode_fraction" in source:
            label = f"sources[{source.get('name', '?')}].train_episode_fraction"
            fractions.append(_validate_train_episode_fraction(source["train_episode_fraction"], label=label))
        else:
            fractions.append(default_fraction)
    if not any(fraction < 1 for fraction in fractions):
        return config
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Training episode seed must be an integer in [0, 2**63)")
    stage = config.get("stage", "action")
    if stage not in ("action", "video"):
        raise ValueError("stage must be action or video")
    sampled = copy.deepcopy(config)
    sampled["sources"] = []
    for source, fraction in zip(sources, fractions, strict=True):
        if fraction == 1:
            sampled["sources"].append(copy.deepcopy(source))
            continue
        source = resolve_source_roots(copy.deepcopy(source))
        columns = ActionColumns(**source.get("columns", {})) if stage == "action" else None
        frame_anchor = (config.get("candidates", {}) | source.get("candidates", {})).get("mode") == "frame_anchor"
        selections = {}
        for root in source["roots"]:
            eligible, _ = _root_episode_eligibility(
                config, source, root, stage=stage, columns=columns, frame_anchor=frame_anchor
            )
            if not eligible:
                raise ValueError(f"No eligible training episodes in {root}")
            count = max(1, int(Decimal(str(fraction)) * len(eligible)))
            ranked = sorted(
                eligible, key=lambda ep: (_fingerprint(["causal-cosmos3-training-sample-v1", seed, root, ep]), ep)
            )
            selections[root] = sorted(ranked[:count])
            logger.info(
                "Training episode selection source=%s root=%s: %s/%s (fraction=%s, seed=%s)",
                source["name"],
                root,
                count,
                len(eligible),
                fraction,
                seed,
            )
        source["episodes"] = selections
        if "read" in source:
            source["read"].pop("episodes", None)
        sampled["sources"].append(source)
    return sampled
