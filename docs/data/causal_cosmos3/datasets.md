# Cosmos3 dataset history for training and validation

The existing Action and Video datasets share history selection while retaining
their own video geometry. These methods support data enumeration; they do not
enable video condition encoding or model-side validation loss.

The separate [frame dataset](frame_dataset.md) keeps its own indexing and frame
labels. Its action/video subclasses retain their respective block alignment and
latent-frame history. Training dataloaders accept frame samples through the
existing greedy batching and collation. Full-history model validation calls their
`make_sample()` directly and reuses the existing evaluator; see [frame validation](frame_dataset.md#模型验证).

All action readers share `ActionColumns`: native action columns require
`target_offset=0`. A nonzero offset is allowed only when `target == state`,
and state-derived targets must use `target_mask == state_mask`. These constraints
are checked when the configuration is constructed, including episode, frame,
split and inference entry points.

Both window and frame readers share `read.tolerance_s` between source timestamp
continuity and video frame matching. When omitted or `null`, it defaults to
`1 / fps` seconds using the dataset's `meta/info.json` FPS; an explicit value in
seconds overrides it. Source timestamps must be finite and strictly increasing,
and each adjacent interval must differ from `1 / fps` by at most `tolerance_s`,
with no additional relative tolerance. The one-frame default permits substantial
timestamp jitter, including intervals near two frames; use a smaller explicit
value when strict detection of missing frames is required.

Dataset construction uses a `fork` pool of eight processes per training rank.
Sources are processed sequentially and reuse one pool per `build_dataset` call;
Action/Video subset roots (including frame datasets) within each source initialize
in parallel and are collected in configured order. Tokenization/prompt callbacks
and shared Action processors are bound in the parent process after collection.
A `Building <source>` progress bar
on global rank 0 (or standalone) advances for each collected subset. Python
constructor exceptions propagate and close the pool and progress bar. Automatic
episode splitting remains serial and is outside this progress bar.

Construction and automatic splitting share source normalization for directories,
directory globs, JSON episode manifests and mixed entries. Episode selections and
configured root order are preserved; omitted camera mappings are inferred from
each subset's metadata in the worker.

Frame validation screens candidate anchors before training starts, using a
separate `fork` pool per rank, with up to eight workers. Each task checks one
selected episode using the existing `read_sample(video=False)` rules. Workers
inherit dataset metadata and callbacks through fork; task messages contain only
subset IDs and episode candidate bounds from `cumulative`. Results contain only
valid indices. Ordered `imap` preserves the original source/root/anchor order
without a separate sorting step. Episodes across all
subsets share the pool, so a single root with multiple episodes can use multiple
workers. Episode selection and train/validation partitioning are unchanged.
Only `EmptyTemporalSampleError` excludes an anchor; other read/label errors
propagate and close the pool before the trainer synchronizes errors across ranks.

Global rank 0 (or standalone) displays `Screening validation episodes`, including
collected/total episodes, valid/skipped anchor counts, rate and ETA. Progress advances
when the next episode in candidate order is collected. Start/completion
logs report workers and elapsed time; the trainer separately logs the DP
synchronization phase. This pool does not decode video or prepare model inputs.
Each rank still screens the full validation set; per-anchor Parquet reads and
the subsequent validation sharding/equal-round rules are unchanged. Legacy
window datasets retain their indices without screening; legacy-only validation
does not create a pool.

## Video latent count

The concrete Dataset owns `num_video_latents(window)`:
[Action implementation](../../../veomni/data/causal_cosmos3/datasets/dataset.py#L442),
[Video implementation](../../../veomni/data/causal_cosmos3/datasets/dataset.py#L526).
It receives a legal Reader `Window` and returns the positive number of video
latent frames **including tail padding**, not the number of latent blocks or
supervised frames. It must use the same geometry as that Dataset's reader plan,
perform no reads, and consume no random state. Empty/illegal windows are rejected
by candidate construction or Reader planning before this method is called.

Training calls it from
[Action `make_sample`](../../../veomni/data/causal_cosmos3/datasets/dataset.py#L446)
and [Video `make_sample`](../../../veomni/data/causal_cosmos3/datasets/dataset.py#L530).
[Validation](../../../veomni/data/causal_cosmos3/datasets/validation.py#L208)
uses the same count for full history. A subclass changing its temporal geometry
must update this method with its read rules; using the wrong count changes
history and thus the conditioning seen by the model. Metadata-only subclasses
need not implement it unless they participate in sample generation/validation.

For example, the Video implementation uses its planned downsampling and padding:

```python
def num_video_latents(self, window):
    return 1 + (window.video_frames - 1) // self.temporal_compression
```

## History selection

The shared base provides
[`select_history(num_latents, *, explicit=None, rng=None)`](../../../veomni/data/causal_cosmos3/datasets/dataset.py#L293).
Both concrete datasets reuse it. Preserve its precedence and units when extending
the datasets:

1. An explicit positive Python integer wins and consumes no RNG. Invalid explicit
   values raise `ValueError`; a value larger than `num_latents` is not clipped.
2. `full_history=True` returns `num_latents` without consuming either RNG.
3. Otherwise draw from the inclusive configured `history_range`, using a supplied
   NumPy Generator or, when omitted, the Dataset's training generator. The range
   is not clipped to the window's latent count.

The returned value is stored in the legacy `history_blocks` field, whose unit is
latent frames. Training callers supply any explicit history and leave `rng`
omitted. Validation supplies an independent generator derived from window
identity, then passes the selected history explicitly to sample construction.

The validation call flow is:

1. [Plan the window](../../../veomni/data/causal_cosmos3/datasets/validation.py#L177).
2. [Derive the history seed and select history](../../../veomni/data/causal_cosmos3/datasets/validation.py#L207)
   through the Dataset's latent count and shared selector.
3. [Call `__getitem__` with explicit options](../../../veomni/data/causal_cosmos3/datasets/validation.py#L210):
   mode/history for Action, history alone for Video. Color jitter is disabled
   in the validation Dataset's initialization config. Existing error handling
   converts ordinary sample failures to empty packs; memory exhaustion propagates.

This leaves initialized and uninitialized training RNG state unchanged and
makes history independent of rank, iteration order and previous validation runs.
For an existing VideoDataset, the direct opt-in is:

```python
from veomni.data.causal_cosmos3.datasets.validation import iter_validation_batches

for item in iter_validation_batches(video_dataset, rank=0, world_size=1, seed=73):
    batch, record, weight = item["batch"], item["record"], item["weight"]
```

Coverage resides in
[shared history selection](../../../tests/data/test_causal_cosmos3_pipeline.py#L713),
[Video enumeration and RNG preservation](../../../tests/data/test_causal_cosmos3_pipeline.py#L2721),
[short windows and failed reads](../../../tests/data/test_causal_cosmos3_pipeline.py#L2824),
and [failure scheduling across ranks](../../../tests/data/test_causal_cosmos3_pipeline.py#L2866).
