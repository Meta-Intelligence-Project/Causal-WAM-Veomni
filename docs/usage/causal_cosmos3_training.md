# Causal Cosmos3 training

For manual checkpoint generation, see [independent inference](causal_cosmos3_inference.md).

`tasks/train_causal_cosmos3.py` connects video/action datasets to the standard
`DiTTrainer` and `DiTModelRuntime`. Start from the
[Action recipe](../../configs/dit/causal_cosmos3_edge_action.yaml) or
[Video recipe](../../configs/dit/causal_cosmos3_edge_video.yaml).
Select dataset roots or JSON episode manifests in the source YAML referenced by `data.train_path`; Action
also requires measured normalization statistics. `sources[].cameras` is
optional: omit it to select `head`/`left`/`right` from the dataset's
`meta/info.json` using OpenWAM-style camera-name rules. For `concat_view`,
automatic selection requires a recognized head camera but permits absent wrist
cameras. Ambiguous wrist names still require an explicit mapping. An unqualified
`hand` or InternData `images.rgb.hand` occupies the left slot when neither wrist
is otherwise identified. Stereo head cameras use the left representative.

An explicit `concat_view` mapping must contain `head`, `left`, and `right`.
`head` must name a real video feature; either wrist may be YAML `null` (not the
string `"null"`) to disable that slot, even if a matching camera exists. For
example, EgoSuite can retain the three-slot layout with one real camera:

```yaml
viewpoint: concat_view
cameras:
  head: observation.images.head_left
  left: null
  right: null
```

Both legacy and frame-sampling Action/Video datasets retain the full canvas:
head above two half-size wrist slots. Empty slots remain black and are skipped
by decoding and color jitter. Samples carry `camera_presence` in head/left/right
order, and prompts describe the real views and black slots. Complete-view
prompts are unchanged. `ego_view` remains an explicit single-camera choice;
`concat_view` never falls back to it.

A non-null camera must exist and have video dtype. A missing or corrupt video
file is a read error, not an empty slot. `CameraReadError` includes data path,
episode, window start, camera and video path. Legacy training returns an empty
sample on a camera read error.

For EgoSuite action training with `frame_anchor`, set `dataset_type: egosuite`
alongside `roots` in each [source](../../configs/data/pretraining/sources/egosuite.yaml).
Training and validation reject the entire window if any observation, including
the endpoint and frames between video samples, has `annotation.bad_frame.pose_hand`
set to true. Video-only training and validation ignore this annotation.
Use separate sources for Body and non-Body if they have separate statistics.

Frame training tries up to 32 distinct anchors per root, including the original
request. If these fail, a multi-root source tries up to three other roots
chosen uniformly without replacement within that source. A single-root source
has no fallback root. Exhausting the selected candidates raises
`NoValidSampleError` even if an untried window would have worked.
Direct reads and frame validation do not retry.

Video decoding defaults to one decoder thread per DataLoader worker to limit
decoder memory residency. Override it with `sources[].read.decode_threads` in
the source YAML; `0` selects automatic decoder threading. This applies to both
Action and Video datasets, including frame sampling, and does not change the
number of DataLoader workers.

Both Action and Video support optional training-only photometric augmentation,
including their separate `frame_anchor` datasets:

```yaml
data:
  color_jitter:
    enabled: true
    brightness: 0.2
    contrast: 0.2
    saturation: 0.2
    hue: 0.0
```

Omitting `color_jitter` or its `enabled` field disables augmentation. Explicit
`enabled: false` also preserves the original pixels and draws no random factors.
Defaults for the four strengths are `0.2`, `0.2`, `0.2`, and `0.0`.
`enabled` must be a boolean; strengths must be finite nonnegative numbers, with
`hue <= 0.5`. Unknown fields are rejected during Dataset initialization.

Each successful training read samples one set of factors for the entire window,
including every camera, history/condition frame, future target and repeated tail
frame. Reading the same window again samples new factors. Brightness, contrast
and saturation use independent factors from `[max(0, 1-strength), 1+strength]`;
hue uses `[-strength, strength]`. Operations run in that fixed order using
torchvision Tensor functionals; zero-strength operations are skipped. There is
no additional application probability. Contrast computes a grayscale mean for
each camera/frame separately. Camera rectangles are processed independently;
empty slots and pixels outside those rectangles are preserved.

`LeRobotDataset.__getitem__()` and `LeRobotFrameDataset.__getitem__()` apply
jitter after `make_sample()` and before packing/VAE encoding.
RGB uint8 `[3,T,H,W]` pixels are processed in
float32 `[T,3,H,W]` chunks, clipped at each operation, then rounded back to uint8.
Chunks share the same factors and bound temporary memory. Actions, states,
timestamps, masks and token counts are untouched. A zero-strength configuration
and samples without video also bypass augmentation without drawing random factors.

For direct Dataset use, pass `color_jitter={"enabled": True}` and read with
`dataset[index]`. The Dataset's initialization config is the only augmentation
switch; `__getitem__()` has no per-read override. `split_dataset_config()` sets
`color_jitter.enabled: false` on the held-out configuration before the trainer
constructs its separate validation Dataset. When constructing a validation
Dataset directly, omit `color_jitter` or set `enabled: false`.
Frame validation continues to call `make_sample()` directly with full history.
Direct `make_sample()` and independent inference use unaugmented reader paths.

Augmentation draws factors with Python's standard `random.uniform`, using the
framework/DataLoader worker initialization. It owns no separate generator or
Dataset checkpoint state. The trainer retains the restart semantics below.

Cosmos3 action/video data recovery always uses **restart**, without a mode flag
or YAML switch. Model, optimizer, scheduler, training step and training RNG
state are restored; data starts from a fresh stream in the resumed epoch.
Sample order and losses after resume need not match uninterrupted training.
The Cosmos3-specific dataloader adapter returns no cursor state, so background
prefetch does not copy residual raw videos from the packing buffer. Its
checkpoint callback ignores old data cursors and records
`data_resume_mode: restart`; the existing `loader/rank_{R}.pt` layout retains a null placeholder.
Worker lifetime settings and the shared VeOmni iterator/checkpoint components
are unchanged. This removes snapshot copying, but does not guarantee that all
host-memory growth is eliminated.

The model package separates input preparation in `cosmos3_condition`, the
trainable network in `cosmos3_transformer`, and shared implementations in
`cosmos3_core`. The condition and network packages each own their config and
model registration. See the [source layout](causal_cosmos3_network.md#代码组织)
for responsibilities and import paths.

Data code lives in `veomni/data/causal_cosmos3/`: `readers/` handles LeRobot
and video I/O, `transforms/` handles action/state processing, camera layouts
and prompt tokenization, and `datasets/` builds datasets, source sampling and
dataloaders. Package-level imports remain available; direct module imports
use these subpackages.

`LeRobotDataset` in `datasets/dataset.py` owns metadata, camera layouts,
task/subtask captions, window enumeration and lookup, history selection, common
sample metadata and prompt tokenization, sampling RNG state, and `__getitem__`
error handling. Its initialization requires no action columns, processor or
statistics. `CandidateConfig.validate()` checks window settings independently;
passing an action geometry also checks action-block alignment.

Subclasses implement `make_sample()` and may restrict the exclusive frame bounds
through `_episode_bounds(length)`. The default bounds cover the whole episode.
`ActionDataset` restricts them for `target_offset`, plans action reads in
`plan_read_window()`, and keeps task sampling, action/state processing, conditions and token
budgeting in `make_sample()`. It uses `get_window_metadata()` for one shared index lookup,
`select_history()` for history in **latent frames**, and `prepare_sample()` to
attach common fields and tokenize the final prompt after task fields are set.
The existing output key `history_blocks` retains that latent-frame unit.
Both subclasses expose `num_video_latents(window)` so training and validation
count the same padded video latents. `select_history(..., rng=...)` accepts an
independent validation generator; omitted `rng` retains training behavior.
See the [dataset history contract](../data/causal_cosmos3/datasets.md).
Explicit history does not consume sampling RNG; Action preserves the original
read-success, task-selection, history-selection order. Direct `make_sample()`
calls propagate errors, while `__getitem__` logs and skips ordinary sample
failures and propagates resource exhaustion.

`VideoDataset` implements its own `plan_read_window()` and `make_sample()` on this base.
It reads only timestamps, task indices and videos, even when the source also
contains action/state columns. No action template, statistics or action/state
payload fields are needed. Its deterministic stride is `2` when `source_fps > 16`
and `1` otherwise, including exactly 16 FPS. All cameras use this stride and the
same timeline. The prompt's FPS is `source_fps / stride`; decoding positions
still use the stored timestamps and video offsets.

Video blocks have a fixed latent-frame size (`latent_block_size`, default 2).
The reader pads raw frame intervals to a multiple of
`stride * temporal_compression * latent_block_size`, so changing stride does not
change the latent block size. Video defaults to random history in `[1, 32]`;
`full_history=True` or an explicit `make_sample(index, history=...)` use the shared
history mechanism. The first latent is the sole video condition (`[0]`). Common
helpers calculate valid video latents and text/clean-video/target-video token
counts; Action adds its own action/state counts. Neither history nor block sizes
count raw video frames.

For dataset-level use:

```python
from veomni.data.causal_cosmos3 import CandidateConfig, VideoDataset

dataset = VideoDataset(
    root,
    source="video_source",
    tokenize=tokenize,
    # cameras is optional. Omit it to auto-select from meta/info.json;
    # the mapping below is an explicit override.
    cameras={"head": "observation.images.head"},
    viewpoint="ego_view",
    candidates=CandidateConfig(mode="segmented", max_actions=160),
    latent_block_size=2,
    history_range=(1, 32),
)
sample = dataset.make_sample(0, history=8)
```

`CandidateConfig.max_actions` retains its existing name but represents raw frame
intervals for Video; it need not be an action-block multiple. Both datasets use
the same `Window` and `read_window()`. Explicit `plan_window(..., columns=None)`
selects video/task-only reading; omitting `columns` retains the default Action
schema. `Window.real_intervals` and `Window.intervals` expose the common units
while retaining the existing `real_actions`/`actions` storage fields for Action
callers and validation records. Video windows have `columns`, `action_width` and
`state_width` set to `None`, without dummy action/state tensors.

The shared `build_dataset(config, tokenize, ...)` factory selects the Dataset
using the assembled configuration's `stage`: `action` or `video`. The training
entry requires an explicit `data.stage` in the DiT recipe; standalone factory
callers retain the existing Action default.
It replaces the former `build_action_dataset` entry point. Each invocation uses
one stage for all sources. Source/root resolution, episode selections, candidate
overrides, seed assignment and both sampling modes use the same implementation.
Only the Action branch constructs `Geometry`, `ActionColumns` and the cached
`ActionProcessor`; the Video branch never accesses source statistics or action
column settings. Video `geometry` supplies the `VideoDataset` arguments shown
above, and `sample` configures history. Action-only task/geometry settings should
remain in the Action configuration.

See `configs/data/video_datasets.yaml` for video source configuration. After
initializing the usual VeOmni parallel state, build it with:

```python
from veomni.data.causal_cosmos3 import build_dataset

dataset = build_dataset(config, tokenize)
```

When migrating existing callers, import `build_dataset` instead of
`build_action_dataset`. Remove `CandidateConfig.borrow_subtask_frames`; windows
now retain their real boundaries and pad only at the tail. Direct `CausalLayout`
construction also requires `frame_ids` (the video latent frame ID, or `-1` for
other modalities) and per-sample `block_sizes`. Prefer `build_packed_layout()` to
derive these fields from sample metadata.

Trainer and the existing `build_action_dataloader()` helper now call this shared
factory. The shared `split_dataset_config()` partitions episodes for either
stage before construction, and `iter_validation_batches()` enumerates either
stage. Condition, Packing, model loss and the validation executor support both
stages. `parse_causal_cosmos3_args()` in `tasks/train_causal_cosmos3.py` reads
the DiT recipe and CLI overrides, extracts `data.stage`, `data.geometry`,
`data.candidates`, `data.sample` and `data.color_jitter`, and loads the source YAML once. Configure
`sampling`, optional `validation`, and either `sources` or `sampling_groups` in that file; keep experiment
parameters in the DiT recipe. The function returns `(args, dataset_config)`
using the existing DiT argument classes and sets
`model.condition_model_cfg.stage` from the recipe's `data.stage`.

`CausalCosmos3Trainer(args, dataset_config=dataset_config, tokenize=tokenize)`
copies the assembled config and checks the effective model interface before
model construction. It never reopens the source YAML. Training and validation
use this same config, including its `validation` episode split. Global rank zero
saves `dataset_config.yaml` under `train.checkpoint.output_dir` after dataset
construction; unlike `veomni_cli.yaml`, it includes the extracted experiment
settings and expanded source YAML contents. Root globs remain configured patterns;
the snapshot is not a persisted episode split or a data-cursor checkpoint.

The shared base builds an explicit `windows` index during initialization for all
candidate modes. Each row stores the episode metadata row, actual start frame,
valid source-frame interval count and subtask text ID for one candidate. A count
of N intervals covers N+1 frames, so the shared variable is `frame_intervals`.
`get_window_metadata(index)` resolves the index and episode metadata;
`plan_read_window(index)` creates the file-access and padding plan without I/O.
Video and action data are loaded on
demand. Frame windows select their text by start frame, while segmented windows
retain their original subtask boundaries and text. The four-column
`int64` index uses 32 bytes per candidate, excluding temporary construction data.

All candidate modes retain the real window extent. The reader rounds the output
length up to an action block and pads only at the tail: state/action repeat their
respective final values, and video queries clamp to the last real frame. Padding
does not read adjacent subtask content to fill a block or change the window's
start or valid length. Action validity and video latent validity are computed
from the real extent; purely padded positions are excluded from supervision,
while token budgets include the full padded length. A latent containing both
real sampled frames and padding remains valid. Frame windows can still cross
subtask boundaries according to their configured size; this is window selection,
not padding. Long segmented ranges retain their existing right-aligned tail window.

Set `candidates.max_actions: -1` to disable length-based windowing in both
`frame_window` and `segmented`. With `use_subtask: true`, each complete subtask
becomes one sample with its subtask text; episodes without valid subtasks fall
back to one complete episode with task text. With `use_subtask: false`, each
complete episode becomes one sample with task text. These ranges cover their
valid action steps; `start_stride` and `overlap` do not
alter them, and the reader still pads the tail to a complete block. Positive
`max_actions` values retain the existing windowing behavior.

```bash
torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py \
  configs/dit/causal_cosmos3_edge_action.yaml
```

For video pretraining, use `configs/dit/causal_cosmos3_edge_video.yaml` instead.

For action/video pretraining before RoboTwin C2R, use
[the frame pretraining recipe](../../configs/dit/pretraining/causal_cosmos3_edge_action_frame.yaml)
with [its AgiBot-only source template](../../configs/data/pretraining/action_datasets.yaml).
Set the base Cosmos3-Edge checkpoint, AgiBot episode manifest and measured
statistics paths before launching. The source follows the existing AgiBot
convention: action targets are next-frame `state_unified` values with
`target_offset: 1`; fit the statistics with those same columns and block geometry.
Training uses policy mode, full history, task captions and one finite candidate
epoch. Task captions also avoid relying on complete subtask annotations: the
local AgiBot example manifest includes unknown subtask IDs such as `-1`.
With text definitions for valid subtask IDs, `subtask_concat` skips -1 segments
and falls back to task if no segments remain. `subtask_single` retains task/subtask
block-start matching and votes for the contiguous segment covering the most sampled
video frames (excluding the endpoint); a winning -1 falls back to task. The learning rate warms up from zero to `5e-5`
over the first 5% of updates, then stays constant. The shared 55D interfaces,
block geometry, multiview layout and optimizer settings match the C2R recipe.
The base-model loading policy skips the original audio/action interfaces;
new action/state parameters follow the model's initialization rules.

```bash
torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py \
  configs/dit/pretraining/causal_cosmos3_edge_action_frame.yaml \
  --model.model_path /path/to/Cosmos3-Edge
```

The pretraining recipe exports HF weights under
`outputs/pretraining/causal_cosmos3_edge_action_frame/checkpoints/global_step_N/hf_ckpt/`.
For post-training, assemble a pretrained root with that export as `transformer/`
and the matching base checkpoint's `vae/` and `text_tokenizer/` directories.
Copying or linking these directories is sufficient. Point the C2R recipe's
`model.model_path` at this assembled root and leave
`train.checkpoint.load_path` unset to start a new optimizer and learning-rate
schedule. The HF export alone does not contain the VAE/tokenizer directories.

For RoboTwin Clean-to-Random post-training, use
[the C2R recipe](../../configs/dit/posttraining/causal_cosmos3_edge_action_frame.yaml)
with [its Clean-only sources](../../configs/data/posttraining/robotwin.yaml).
The source glob selects all 50 tasks and 2,500 Clean demonstrations without an
episode validation split; Randomized data is reserved for simulator evaluation.
Both recipes use ViGAR Policy's betas `(0.9, 0.99)` and weight decay `0.05`,
with the current peak LR set to `5e-5`. Post-training uses 5% linear warmup
and cosine decay to zero.
The C2R recipe enables color jitter with SWAM's brightness/contrast/saturation/hue
strengths `(0.3, 0.4, 0.5, 0.08)`, retaining the fixed operation order described above.
It trains for 5 finite candidate epochs, rather than SWAM's fixed 20k updates.
Adjust `data.samples_per_pack` for samples per pack and `train.grad_accum_iter`
for packs accumulated per rank. The actual global sample batch is their product
times the DP size: both recipes currently use 8 samples per pack and 1
accumulation step, giving 64 samples per update on 8 DP ranks. Keep `train.micro_batch_size: 1`
because each microbatch is one pack. The Cosmos3 model, block geometry,
action processing, multiview layout and loss settings follow the existing frame
recipe. Set `model.model_path` to a compatible pretrained WAM root containing
`transformer/`, `vae/` and `text_tokenizer/`; pretrained action/state weights are
loaded together with the video backbone. This starts a new post-training schedule.

```bash
torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py \
  configs/dit/posttraining/causal_cosmos3_edge_action_frame.yaml \
  --model.model_path /path/to/pretrained/Cosmos3-WAM
```

**RoboTwin C2R with absolute joint targets.** The
[C2R launcher](../../scripts/causal_cosmos3/robotwin_c2r.sh) uses the frame recipe above with
[one Clean source](../../configs/data/posttraining/robotwin_absolute_joint.yaml) for all 50 tasks.
The filtered Clean manifest `statistics/robotwin_clean_2486_train.json` keeps 2,486 episodes.
Evaluation runs separately in the randomized simulator.
The source selects `action_template: robotwin-absolute-joint-v1`. Training and serving read
the same template and statistics. Set `DATA_CONFIG` on both hosts if you edit the manifest or
statistics paths in a copy of the source YAML.

Run the three commands separately. Supply a complete initial WAM directory for training
and a matching exported HF checkpoint for serving. Use the RoboTwin environment for evaluation.

```bash
MODEL_PATH=/path/to/initial-WAM bash scripts/causal_cosmos3/robotwin_c2r.sh train
CHECKPOINT_PATH=/path/to/global_step_N/hf_ckpt bash scripts/causal_cosmos3/robotwin_c2r.sh server
ROBOTWIN_ROOT=/path/to/RoboTwin bash scripts/causal_cosmos3/robotwin_c2r.sh eval
```

Training defaults to eight NPUs and writes to `outputs/posttraining/robotwin_c2r_absolute_joint`.
Set `ASCEND_RT_VISIBLE_DEVICES` and `OUTPUT_DIR` to override those defaults.
[Randomized evaluation](causal_cosmos3_robotwin.md#robotwin-c2r) uses 100 episodes per task.

`ActionFrameDataset` reads native `action_unified[t]` with zero offset. The processor keeps
left joints 0–5, right joints 7–12 (radians) and gripper openings 28–29 for both state and action.
All other slots, including EEF, are masked. Each block conditions on its first state.
Decoding reverses action normalization without adding the initial joints.
The original `robotwin.yaml` continues to use block-relative actions.

Compute the global minimum and maximum separately for each state and action channel. Each selected
Parquet row contributes once, including the recorded terminal action. The bounds are independent
of the training chunk length. The command writes `robotwin_absolute_joint_global_minmax.json`
beside the manifest. Training and inference use these bounds to map the recorded range to
`[-1, 1]`. Training retains the `[-1.5, 1.5]` clipping threshold for out-of-range inputs.

```bash
python scripts/causal_cosmos3/stats_scripts/compute_robotwin_stats.py statistics/robotwin_clean_2486_train.json
```

For offline inference, set `source.action_template` to `robotwin-absolute-joint-v1` and
top-level `statistics` to the global absolute joint file.

The Bash wrapper `scripts/causal_cosmos3/training_scripts/train_video.sh` reuses the root `train.sh`
launcher with `configs/data/video_datasets.yaml` sources. Set `DATA_CONFIG`
to use another source YAML.
Run it in an activated torch_npu/CANN environment. It defaults to NPUs 2,3,4,6;
setting `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3` selects four and derives the process
and shard counts accordingly. `MODEL_PATH`, `DATA_CONFIG`, `OUTPUT_DIR`, and
`DP_SHARD_SIZE` can override its defaults; trailing CLI arguments override the
training settings, for example `--train.max_steps 10 --train.eval_steps 0`.
Its source YAML retains `validation.split_ratio`, and the recipe enables periodic
validation with `train.eval_steps`. CPU tests cover stage propagation, data
splitting, variable-pack gradient accumulation and an optimizer update for both
stages. The Video recipe still requires a real checkpoint/data and multi-device
training smoke test on the target hardware.

Both video and action wrappers use W&B offline mode. With
`train.wandb.enable=true`, run data is saved under
`$OUTPUT_DIR/wandb/offline-run-*` by default. The wrappers create the W&B base
directory before launching training. Set `WANDB_DIR` to use a different base
directory. To move checkpoints and W&B logs together, set `OUTPUT_DIR` on the
wrapper rather than overriding only `--train.checkpoint.output_dir`.


With W&B enabled, DiT/Cosmos3 automatically records these timings on global rank
zero, in seconds per optimizer update (summed across accumulation microbatches):

| W&B metric | Scope |
| --- | --- |
| `timing/data_wait_s` | Host wait for the prefetched batch; not total worker I/O/decode time. |
| `timing/vae_s` | `get_condition()`; VAE encoding in Cosmos3. |
| `timing/forward_s` | Transformer forward, including communication waits. |
| `timing/backward_s` | Backward, including checkpoint recomputation and communication waits. |
| `timing/step_s` | Batch fetch through optimizer completion; excludes step-end callbacks. |

No extra configuration is needed. Device phases use events, read once at step
end without synchronizing between phases. CPU execution uses a monotonic host
clock. Timing values use the existing W&B callback and are not averaged across
ranks. Input transfer, condition preparation and optimizer work are included in
`step_s`, so the component times do not sum to the full step.

Use at least two devices; this migration does not include singleton FSDP2
materialization support. The recipe uses FSDP2, meta initialization, BF16
computation, FP32 optimizer parameters and gradient recomputation.
`cast_forward_inputs: false` preserves FP32 coordinates and diffusion
times; condition processing converts only modality payloads to BF16.
On CUDA and Ascend, time embedding keeps the sinusoid and both Linear layers
in FP32 under autocast, then casts the result to the model compute dtype. Its
frequency constants are computed in FP32 on the input device. Casting the
sinusoid or intermediate time MLP activations to BF16 changes conditioning and
gradients even when the scalar timesteps remain FP32.
SP/CP must remain one. Compilation and DDP are outside the validated recipe.
The model currently uses full, non-reentrant layer checkpointing; runtime
controls for selective recomputation, reentrant mode and custom checkpoint
contexts are not yet connected to its checkpoint calls.

## Assets and model selection

`model.model_path` is the complete pretrained root containing `transformer/`,
`text_tokenizer/` and `vae/`. The entry point resolves these paths and supplies
the real prompt tokenizer to the dataset. Structure and condition configuration
are separate: `model.config_path` and `model.condition_model_path`.

Before loading model weights, the trainer checks the effective structure config
(architecture JSON plus `model.model_config` overrides). Video requires
`action_interface: none` and `state_dim: 0`; Action requires
`action_interface: shared` and positive `action_dim`/`state_dim`.
The trainer reports incompatible settings instead of changing the model heads.
The common Condition JSON may retain its Action default: the experiment stage overrides
that default when Condition is constructed.

The Action Edge recipe selects shared action/state interfaces with 55 channels. Its
weight-loading policy skips audio and the original action interface. With
`initialize_missing_patterns` omitted, all missing parameters, including backbone
parameters, are initialized using the model's initialization rules. A rank-zero
warning lists the affected modules and every missing parameter's name and shape;
the loading report records every skipped and initialized name. Review this warning
to check that the checkpoint contains the expected pretrained backbone weights.
To restrict initialization to action/state parameters, set
`model.model_config.weight_loading.initialize_missing_patterns` to
`["action_*", "state_*"]`; other missing parameters then fail the audit.
Set it to `[]` to reject any missing parameters.
For Nano or Super, select the corresponding structure JSON and a complete
matching pretrained root; changing `variant` alone does not change the model.
These selections do not imply full-weight validation of those variants.

## Independent Action Experts

Choose the architecture with `model.config_path` in a DiT recipe. By default,
`use_action_expert` is `false`. Video, action and state share GEN, and the model ignores
expert dimensions and layer indices. To give action and state their own GEN, set
`"use_action_expert": true` and supply `action_hidden_size`, `action_intermediate_size`
and `action_num_attention_heads` as positive integers in the model JSON. Omitting
`action_intermediate_size` makes the MLP use the backbone intermediate size.
Keep the layer selection in the same JSON. Overrides passed to `from_dict()` can
take effect after the constructor checks the layer indices.
The independent branch shares the backbone head dimension and KV head count. Its query head count must be
divisible by `num_key_value_heads`. The Action stage still uses `action_interface: shared`
for its input/output projections. With `train_generation_only: true` both GEN branches train.

| Architecture | Pretraining recipe | Post-training recipe |
| --- | --- | --- |
| [28 layers, width 2048](../../configs/model_configs/causal_cosmos3/causal_cosmos3_edge_action_28l_2048.json) | [Copy from Video GEN](../../configs/dit/pretraining/causal_cosmos3_edge_action_28l_2048.yaml) | [Load all weights](../../configs/dit/posttraining/causal_cosmos3_edge_action_28l_2048.yaml) |
| [28 layers, width 1024](../../configs/model_configs/causal_cosmos3/causal_cosmos3_edge_action_28l_1024.json) | [Random initialization](../../configs/dit/pretraining/causal_cosmos3_edge_action_28l_1024.yaml) | [Load all weights](../../configs/dit/posttraining/causal_cosmos3_edge_action_28l_1024.yaml) |
| [15 layers, width 1024](../../configs/model_configs/causal_cosmos3/causal_cosmos3_edge_action_15l_1024.json) | [Random initialization](../../configs/dit/pretraining/causal_cosmos3_edge_action_15l_1024.yaml) | [Load all weights](../../configs/dit/posttraining/causal_cosmos3_edge_action_15l_1024.yaml) |
| [Nano, 36 layers, width 1024, 32 Q heads](../../configs/model_configs/causal_cosmos3/causal_cosmos3_nano_action_36l_1024.json) | [Interpolate from Nano Video GEN](../../configs/dit/pretraining/causal_cosmos3_nano_action_36l_1024.yaml) | [Load all weights](../../configs/dit/posttraining/causal_cosmos3_nano_action_36l_1024.yaml) |

Omit `action_layer_indices` to connect every layer. An explicit list must be nonempty,
strictly increasing and within the zero-based backbone layer range. For example, these
fields connect only the first 14 layers of Edge.

```json
{
  "use_action_expert": true,
  "action_hidden_size": 1024,
  "action_intermediate_size": 4608,
  "action_num_attention_heads": 8,
  "action_layer_indices": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
}
```

Each selected layer creates one Action block at the corresponding backbone index.
Other layers pass through action/state hidden states and exclude their keys and
values from video attention. The selected layers retain the task's visibility rules.

Omit `model.model_config.weight_loading.action_expert_init` when sharing GEN.
For pretraining with an independent expert, this option defaults to
`random`. Use `copy_video_gen` to fill missing Action parameters from matching
Video GEN tensors at the same layers. Shapes must match. Loaded weights take
precedence over copies. A nonempty `initialize_missing_patterns` restricts the
remaining random initialization. An empty list requires a complete checkpoint
even when copying is configured. Post-training recipes use this strict setting.
The initialization policy is omitted from exported model configs.

For Nano, `interpolate_video_gen` initializes the 1024-wide Action branch from
the 4096-wide Video GEN at the same layer. Both branches use 32 query heads,
8 KV heads and head dimension 128. The loader copies equal shapes directly.
For differing shapes it applies FastWAM's sequential FP32 linear interpolation
along each resized axis with aligned endpoints. For matrices whose last axis
changes, it scales the resized weight by the square root of the source-to-target
input width ratio. Thus Q/K/V receive a factor of 2, while O receives a factor
of 1. This policy requires equal query head counts. The pretraining recipe
initializes the action/state input and output interfaces and modality embeddings
separately. The post-training recipe loads a complete three-expert checkpoint.

Pass the recipe to `train.sh` after the training script. Set the data paths in the
source YAML or pass `--data.train_path` to select another dataset configuration.

```bash
bash train.sh tasks/train_causal_cosmos3.py \
  configs/dit/pretraining/causal_cosmos3_edge_action_28l_2048.yaml \
  --model.model_path /path/to/Cosmos3-Edge
```

## Training parameters

`model.optimizer.eps` controls the AdamW numerical stability epsilon and defaults
to `1e-8` when omitted. The Action recipe explicitly uses `1e-8`; the Video recipe
uses `1e-6` to match the original Cosmos video optimizer. This changes Video's
previous implicit `1e-8` value. It is unrelated to diffusion noise or RMSNorm epsilon.

`model.model_config.train_generation_only` defaults to `false`. Both Edge
recipes enable it; the Action recipe matches the original action-training optimizer scope.
`Cosmos3Model.freeze_model()` is called by the official runtime before FSDP
wrapping, weight loading and optimizer construction. It selects GEN attention,
GEN MLP/norm parameters, the UND key norm read by GEN, time embedding,
video/action/state projections and action/state modality embeddings. Other
parameters are frozen. Optimizers consume the resulting `requires_grad` flags.

One microbatch is one packed list of samples, so
`train.micro_batch_size` must be one. Set `train.grad_accum_iter` in the DiT
training YAML to a positive integer to choose the number of packs each DP rank
processes before an optimizer update. Both Edge recipes set it to two. The
Cosmos3 entry point uses its local `configure_gradient_accumulation` function
to set the framework's internal
`global_batch_size = micro_batch_size * dp_size * grad_accum_iter`,
so changing DP size preserves the requested accumulation count. For example,
two accumulation steps mean global batch 16 with eight ranks and global batch
8 with four ranks.

Omit `train.global_batch_size` when specifying `train.grad_accum_iter`.
Existing configurations that only specify `train.global_batch_size` retain
the standard VeOmni derivation. If both are present, `train.grad_accum_iter`
takes precedence. Set `train.grad_accum_iter` in the YAML. The entry point
extracts the local option before constructing the
original `VeOmniDiTArguments`; shared DiT argument classes remain unchanged.
The conversion reuses the standard batch configuration and training loop.
`train.max_steps` counts optimizer updates per epoch for token-budget packing.

Without `data.samples_per_pack`, `data.max_seq_len` is the greedy packing budget. An oversized individual
sample may still form a singleton pack; this setting is not a hard memory
limit. `data.dyn_bsz_buffer_size` controls packing lookahead.

For finite `frame_anchor` epochs, set `data.samples_per_pack: 8` beside
`data.max_seq_len` in the DiT recipe, and use `sampling: sample_uniform` in the
source YAML. Both action and video support this path. Each pack then contains
exactly eight samples, and `max_seq_len` and `dyn_bsz_buffer_size` are ignored.
`micro_batch_size: 1` still means one pack per forward, while `grad_accum_iter`
counts packs per rank per update. With B samples per pack, D DP ranks and A
accumulation steps, an update consumes B × D × A samples. After the episode
validation split, N training candidates give `ceil(N / (B * D * A))` updates
per epoch. The sampler shuffles with seed + epoch and repeats the shuffled
prefix to fill the last complete update, including when N is smaller than
one update. These repeated real samples participate in the ordinary loss.

Use `train.max_steps: null` and `train.num_train_epochs` to consume full epochs;
an explicit `max_steps` caps updates **per epoch** for debugging. The existing
LR scheduler receives the effective updates per epoch times the epoch count.
Set `data.samples_per_pack` in the YAML. This option is extracted
locally by the Cosmos3 entry point and saved in `dataset_config.yaml`.
Without it, existing `source_weighted` sampling and token-budget packing retain
their behavior. Fixed packs also support `source_weighted`:
set a positive `train.max_steps` for optimizer updates per epoch. These weighted
loaders remain infinite; the trainer bounds consumption, without an index sampler
or a `len(dataset)` calculation. Every source must still use `frame_anchor`.

Cosmos3 source YAML has its own schema; the causal trainer disables the
generic text multisource tracker that expects a `names` field.
It owns `sampling`, `validation` and `sources` or `sampling_groups`. The DiT recipe owns
`data.stage`, `data.geometry`, `data.candidates`, `data.sample`, packing and
dataloader options, plus the optimizer-step, accumulation and seed settings in
`train`. Set `stage`, `geometry`, `candidates` and `sample` directly in the DiT
YAML; these experiment settings have no per-field CLI flags. The entry point
passes them unchanged to the dataset factory, which validates their fields and
values. Standard DiT options such as `--data.train_path` and `--train.max_steps`
still support CLI overrides.

The `256` resolution bucket uses head-view sizes `(256, 256)`, `(320, 256)`
and `(256, 320)` in `(width, height)` order, selected by the closest aspect ratio.
For `concat_view`, the wrist row adds half the head-view height to the canvas.

The condition model performs VAE encoding, timestep/noise sampling and packing.
VAE encoding primes the causal cache with the first frame, then uses temporal
chunks selected from the composed canvas: 32 frames for both the 256 and
480 tiers, and 8 for higher tiers. The final partial chunk is encoded without
extra temporal padding; caches are cleared between samples and on failure.
Its `stage` setting defaults to `action`. `prepare()` processes the whole video
batch first, then the whole action batch inside one `has_action` branch,
preserving the video-before-action noise draw order and the all-FD special case.
With `CausalCosmos3ConditionConfig(stage="video")`, preparation skips action
fields, action noise and action targets, and passes `current_actions=None` and
`has_action=False` to Packing. Stage/sample mismatches and video-stage `epsilon_action` are rejected
before RNG draws. The final dtype conversion only touches payloads returned by
Packing.

Packing keeps three responsibilities: `build_packed_layout()` registers final
token spans, `build_position_ids()` constructs CPU FP32 mRoPE coordinates, and
`pack_model_inputs()` assembles payloads, timesteps and supervision masks.
All three accept keyword-only `has_action=True` for compatibility with Action
callers. Video uses the same text, clean-video and current-video path with
`has_action=False`; action/state spans have zero length, `action_rows` is `None`,
and no action/state payload or action supervision mask is returned. Only populated
modality buffers are concatenated. Temporal padding remains in the input sequence
and is excluded from video supervision; history visibility retains its latent-frame
budget. Packs contain one stage, and action tensors are rejected in Video mode.

Pure-video `prepare()` → Packing → `Cosmos3Model.forward(targets=...)` → backward
is covered with real CPU FP32/BF16 tests using `action_interface="none"` and
`state_dim=0`. Loss always handles video and only processes action when action
targets exist. Video returns only `video_loss`; Action keeps both loss entries.
The trainer checks and propagates the assembled experiment stage to Condition before
construction, so the training and validation paths select the same preparation
and loss behavior. Video needs no separate Trainer, Condition or Packing class.

Its timestep stream uses `train.seed + dp_rank`, and its device-local noise
stream adds 32768 to that seed. DP ranks therefore draw independently while
single-rank behavior is unchanged. DCP stores and restores both stream states
per rank rather than reseeding at a resumed optimizer step.
`Cosmos3Model.forward(targets=...)` returns `outputs.loss`, with separate
weighted video/action losses. Loss normalizes each sample by active elements,
then averages all samples within a pack, including fully conditioned samples
whose loss is zero and remains connected to the gradient graph. This does not
implement averaging over supervised samples across a whole optimizer update.
The standard trainer applies gradient
accumulation and FSDP applies DP averaging. Padding and conditioned positions
are excluded using the registered masks.

## Checkpoints

Use the native DCP manager. `train.checkpoint.load_path` points to a
`checkpoints/global_step_N` directory. Full non-LoRA restoration skips HF
initialization and restores model, optimizer, scheduler, training state,
and the condition model's timestep/noise generators. The Cosmos3 dataloader
restarts its stream in the restored epoch instead of restoring a data cursor.
Frozen parameters remain in full DCP checkpoints; restoring does not initialize
action/state heads again. Preserve the same GEN selection and optimizer
configuration when resuming.

Restart recovery does not reproduce the uninterrupted sample sequence or later
losses. The Cosmos3 adapter deliberately omits loader snapshots, including raw
video buffers, while retaining training progress and RNG recovery. The shared
dynamic loader keeps its existing exact-replay limitations; validate the selected
worker configuration and topology independently.

## Sampling groups across dataset files

Use `sampling: source_weighted` with `sampling_groups` to control category
probabilities while keeping every candidate within a category equally likely.
For example, this mixture gives robot and ego 50% each, regardless of their sizes:

```yaml
sampling: source_weighted
validation:
  split_ratio: 0.05
  seed: 73
sampling_groups:
  - name: robot
    weight: 1
    datasets:
      - name: robocoin
        config: ./robocoin.yaml
      - name: agibot
        config: ./agibot.yaml
  - name: ego
    weight: 1
    datasets:
      - name: egosuite
        config: ./egosuite.yaml
```

Each child file uses the existing `sources` format. Keep separate sources for
different statistics, action columns or camera layouts; no statistics are merged.
The `datasets` layer only organizes files, and adds no sampling step or weight.
Within robot, a source with 300 candidates has three times the total probability
of a source with 100 candidates; every individual candidate has the same probability.
Selection is with replacement, so equal category weights give expected proportions,
not an exact quota in each optimizer batch.

The same `sampling_groups` organization also supports `sampling: sample_uniform`
(the default when `sampling` is omitted). All sources are concatenated, and both
group and source weights are ignored, including zero weights. Group weights may
be omitted in this mode. With `data.samples_per_pack`, training uses the existing
finite epoch sampler, traversing all candidate indices with tail padding as needed.
Category proportions then follow candidate counts rather than configured weights.

`config` references are relative to the referring YAML. Existing source `roots`
and `statistics` path semantics are unchanged. Only child `sources` are imported:
child top-level options are not inherited, and child source weights are ignored
for grouped sampling. Used independently, those same child files retain their
original behavior. Group names, dataset names within a group and expanded source
names must be unique. Loading and building do not deduplicate roots across sources;
automatic validation splitting retains its requirement for unique source roots. Nested
`sampling_groups` references are not supported.

The training entry calls
[load_dataset_config](../../veomni/data/causal_cosmos3/datasets/config.py#L43)
before splitting episodes. Direct Python callers should use it as well:

```python
from veomni.data.causal_cosmos3 import load_dataset_config, build_dataset

config = load_dataset_config("/path/to/mixture.yaml")
# Add stage/geometry/candidates/sample settings just as for a legacy sources config.
dataset = build_dataset(config, tokenize=tokenize)
```

The saved `dataset_config.yaml` contains expanded sources and classification
metadata, so it can be reloaded without the child YAML files. Source names use
`group/dataset/original_name`; each source also retains `sampling_group`,
`dataset_name` and `original_name`. Training samples keep this leaf `source`
identity, while the weighted sampler's `source_name` identifies the group.

Automatic validation still splits episodes per original source and honors
`max_episodes_per_source` at that level. It enumerates held-out data with
`sample_uniform`, including sources whose training group has zero weight.
In `source_weighted` mode, positive-weight groups with no remaining training
candidates are errors, and zero-weight groups are excluded from the training sampler. Fixed and token-budget
packing both work unchanged. For continuous weighted training use
`num_train_epochs: 1` and a positive `max_steps`.

See the [pretraining mixture](../../configs/data/pretraining/sampling_groups.yaml) and
[design and compatibility details](../design/causal_cosmos3_sampling_groups.md).

## JSON episode manifests

Each source's `roots` remains a list. Entries can be LeRobot directories,
directory glob patterns, or explicit JSON manifest files. Both Action and Video
use the same resolution rules. For example, an Action source can select episodes
from a manifest while another source continues using directory globs:

```yaml
sources:
  - name: lingbot
    roots: [/data/manifests/lingbot_selected.json]
    weight: 1
    statistics: '{root}/meta/causal_action_stats.json'
    viewpoint: concat_view
  - name: robotwin
    roots: [/data/robotwin/task_*/clean]
    weight: 1
    statistics: '{root}/meta/causal_action_stats.json'
    viewpoint: concat_view
```

The JSON file contains an array of records:

```json
[
  {
    "lerobot_uuid": "c5e36836-473a-4c68-93b6-38328b6dce41",
    "lerobot_path": "/data/lingbot/AgileX/task_a",
    "dataset_name": "lingbot-GM-100-processed",
    "episodes": [2, 4, 20, 22]
  },
  {
    "lerobot_uuid": "c62a3784-a340-4677-ad97-48a03c8f851d",
    "lerobot_path": "/data/lingbot/GalaxeaR1Pro/task_b",
    "dataset_name": "lingbot-GM-100-processed",
    "episodes": [3, 9, 15]
  }
]
```

`lerobot_path` and `episodes` are required. Episode IDs are actual metadata
`episode_index` values, not row numbers; only these episodes contribute candidate
windows. IDs use the existing integer-list episode selection. Records with an empty list
are skipped; a source with no selected roots fails at startup. Unknown episode
IDs fail with or without automatic validation splitting.

`lerobot_uuid` and `dataset_name` are optional descriptive fields and do not
change source grouping or sampling weights. All records belong to the enclosing
YAML source and share its camera, column, geometry and processing settings.
`statistics: '{root}/...'` expands against each resolved LeRobot directory.
Sampling remains window-based; the manifest selects eligible episodes without
adding another random sampling stage.

The loader uses `lerobot_path` directly. Manifest paths must name individual files; glob expansion selects
directories only. Directory and JSON entries can coexist in one `roots` list:
directory entries use all their episodes and JSON entries use their listed
episodes. Duplicate resolved directories within a source are rejected, including
duplicates across manifests or between a manifest and a directory entry.

For all three input forms, resolved roots missing `meta/info.json` are skipped
with a warning naming the source and root, before validation splitting or Dataset
construction. Their episode mappings are removed as well. A source with no
remaining roots fails at startup. Existing but malformed or unsupported metadata
still raises an error; missing payload files are not covered by this filtering.

A source containing JSON manifests must omit both `episodes` and `read.episodes`
to avoid competing selections. Directory-only sources retain both existing
episode-selection forms. When automatic validation is enabled, the shared
[`resolve_source_roots`](../../veomni/data/causal_cosmos3/datasets/pipeline.py#L149)
expands the manifests before splitting. Train and validation configurations
then contain concrete directories and their respective episode lists, so dataset
construction does not reread the original manifest. Across training restarts,
keep the manifest and dataset metadata stable to preserve selection and resume
ordering, just as for directory-based inputs.

### Per-episode frame windows

With `candidates.mode: frame_anchor`, set `episode_window_index` alongside
`roots` on each source that uses curated windows. Omit it for full episodes.
For example, a robot child YAML in a `source_weighted` mixture can contain

```yaml
sources:
  - name: agibot
    roots: [/data/manifests/agibot.json]
    episode_window_index: meta/unified_train_index.jsonl
    viewpoint: concat_view
    statistics: /data/statistics/agibot.json
    read: {decode_threads: 1}
```

The reader resolves the path separately for each root. If the file is missing,
it logs a warning and uses all frames of the selected episodes in that root.
The manifest controls episode selection. Each JSONL record, for example
`{"episode_index": 0, "window": [31, 1148]}`, restricts one selected episode.
If a record is missing, the reader uses the full range for that episode and
logs the number of missing selected records per file. Other windows still apply.
To exclude an episode, remove its ID from the manifest.
Supply two integer frame numbers per window, inclusive on the left and exclusive
on the right. The reader clips each window to the episode bounds. Empty,
reversed and disjoint windows produce zero candidates and a summary warning.
Duplicate records for selected episodes still fail at startup.
Unselected episodes need no record. Keep the index stable across
splitting, statistics fitting, training and validation.

Anchor spacing starts at the lower bound. Both directions of block expansion,
the final observation and every offset target must stay inside the window.
The reader retains original episode frame numbers and timestamps. Automatic
splitting and each dataset construction scan the index independently.
Sampling does no JSONL I/O.

## Automatic episode split

Configure the held-out episode split in the source YAML at
`data.train_path`, such as
[`action_datasets.yaml`](../../configs/data/action_datasets.yaml):

```yaml
validation:
  split_ratio: 0.05
  max_episodes_per_source: 100
  seed: 73
```

All eligible `(resolved root, episode ID)` pairs within each source form one
pool. For a source with N >= 2, the validation count is
`min(ceil(split_ratio * N), max_episodes_per_source, N-1)`. The split ratio must
be a finite number strictly between zero and one. The cap must be a positive
integer; omit it or set it to `null` to use only the ratio and training-data
requirement. The seed must be an integer in `[0, 2**63)`, and defaults to 42.
Unrelated validation configuration keys are preserved without a key whitelist.

The cap applies to each source independently, after pooling all its roots.
Three sources capped at 100 can provide up to 300 held-out episodes. Each
source with at least two eligible episodes retains training data and supplies
held-out data. Single-episode sources remain in training; startup fails if no
source can supply validation episodes. Individual roots can fall entirely on
either side. For `frame_anchor`, eligibility requires a complete block plus its
terminal observation inside the selected range. Action accounts for
`target_offset`, and video uses the applicable sampling stride. Legacy modes
require at least two readable frames. Excluded episodes are listed in the
in-memory split summary.

Selection uses a stable SHA-256 order derived from the seed, resolved root and
episode ID. Source/root ordering, training seed, source sampling weights, DP
rank and world size do not change membership. Source names must be unique,
and the same physical root cannot occur twice across automatic-split sources.
Copies at different paths are not detected as duplicates.

The trainer uses the held-out episodes' exact complement for training. It
retains the held-out source configuration as `trainer.base.validation_config`
and the split summary as `trainer.base.episode_split_manifest`. When
`validation.split_ratio` is absent, all configured episodes remain available
for training and `validation_config` is `None`. With a held-out dataset, the
Cosmos3 evaluation callback computes the selected stage's validation loss at the
configured cadence. Validation and Condition stages must match; validation does
not change the Condition stage automatically.

For direct use, call
[`split_dataset_config`](../../veomni/data/causal_cosmos3/datasets/split.py),
which replaces both Action-specific split entry points:

```python
from veomni.data.causal_cosmos3.datasets.split import split_dataset_config

train_config, heldout_config, manifest = split_dataset_config(config)
```

Both outputs inherit camera, geometry, candidate, sample, processing and
normalization settings. The held-out configuration disables color jitter;
the training configuration retains the supplied augmentation settings.
Root-specific statistics keep their original
`{root}` resolution; statistics are neither refitted nor audited for original
episode membership. The episode cap limits episodes only, leaving candidate
window generation unchanged.

Source `episodes: [0, 3]` can restrict the input universe before splitting.
An `episodes` mapping can select IDs per resolved root and must cover every
root in the source. Lists under `read.episodes` are also supported. Unknown
episode IDs, duplicate roots and conflicting selections fail at startup.

Every startup, including checkpoint resume, recomputes membership from the
current source configuration and metadata. Splitting reads metadata only,
does not consume training RNG and does not copy payload files. No split file
or checkpoint sidecar is read or written; old `data_split.json` files are
ignored. The in-memory summary records per-source/root counts, episode
membership and a split ID. Dataset-construction errors are synchronized across
the model's DP group.

## Fixed validation data

When automatic splitting is enabled, `CausalCosmos3Trainer` also builds
`trainer.base.validation_dataset` through the existing `build_dataset()`
factory, using the held-out configuration with `sampling: sample_uniform`.
Validation enumeration reuses `ActionDataset` or `VideoDataset` instances,
enumerating every held-out source regardless of training weights. Geometry,
cameras, processing, normalization, sample and candidate settings are inherited
from the assembled dataset configuration. Without `validation.split_ratio`,
`validation_dataset` and `validation_config` are `None`.

Frame candidates also use this evaluator. With `candidates.mode: frame_anchor`,
set `sample.full_history: true`. Before DP sharding, each rank screens the
held-out anchors once with [validate_candidate](../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L321).
The evaluator caches the valid indices and calls `make_sample()` for each
assigned index with a fixed mode and full history. This preserves the selected
blocks and caption without consuming training RNG. When `sample.mode` is omitted, the evaluator uses the
constructed Dataset's default (`policy` for frame Action, `joint` for old Action).
Frame records contain `anchor/past/future/video_stride`
and effective lengths. They omit `history_seed`. Each window retains its own
time/video/action noise seeds across pack sizes. Frame read errors
propagate through the evaluator's cross-rank error synchronization. The old
window Dataset behavior described below retains its existing records and seeds.

For legacy window datasets, every candidate of each held-out episode is retained. Global and source-level
`candidates` settings are shared with training: `frame_window` uses the same
window size and start stride, and `segmented` uses the same subtask boundaries,
overlap, fallback and tail padding. Each subtask keeps its own start, valid
length and text even when padded output lengths are equal.
The episode cap does not impose a window cap.

FD, ID and Policy runs retain their own mode. A `joint` run expands each window
once for each of FD, ID and Policy, including modes with zero training sampling
weight. Video enumerates each window once with mode `video`. One iterator accepts
one stage; mixed Action/Video datasets are rejected. History is fixed per
candidate, shared across Action modes, and follows the training `full_history`
or `history_range` settings through the same Dataset methods. The independent
history generator neither initializes nor advances the training generator.

[`ActionDataset.make_sample()`](../../veomni/data/causal_cosmos3/datasets/dataset.py)
accepts explicit `mode` and `history` arguments. These values are
resolved before prompt formatting, tokenization, condition indexes and token
length calculation. Training `__getitem__()` delegates to this method with its
original default sampling behavior. `VideoDataset.make_sample()` accepts explicit
`history` without an Action task argument. Validation supplies these fixed inputs, so
training sampling RNG is not initialized or consumed. Subtask captions fall back
to task text. If neither provides nonempty text, prompt formatting raises a
`ValueError`; `__getitem__` logs the failure and returns the existing empty-list
skip marker. Empty or whitespace-only custom prompts are also rejected before
tokenization. Training skips these candidates, and validation retains an empty
pack with `weight=0`, as it does for failed reads. Sample errors are caught
and logged on every occurrence by `__getitem__`, which validation also calls with
fixed mode/history. `make_sample` propagates errors directly; memory exhaustion
also propagates through `__getitem__`. There are no success/failure counters;
dataset state stores only the RNG state and ignores legacy checkpoint counters.
The inspection iterator yields one window at a time.

```python
from veomni.data.causal_cosmos3.datasets.validation import iter_validation_batches

dataset = trainer.base.validation_dataset
parallel = trainer.base.model.parallel_state
seed = trainer.base.validation_config.get("validation", {}).get("seed", 42)
for item in iter_validation_batches(dataset, parallel.dp_rank, parallel.dp_size, seed=seed):
    batch, record, weight = item["batch"], item["record"], item["weight"]
    # batch is {"samples": [sample]}, or {"samples": []} for a failed read.
    # record and weight are evaluator metadata.
```

Each call creates a finite iterator starting from the beginning. It visits sources
and roots in sorted order, retaining each dataset's candidate order, and computes
fixed mode/history/seeds only for the current sample. It reads in the calling
process, without building or storing a separate full validation plan. Each DP rank
receives an equal number of rounds for each mode. Repeated legal samples pad the
final round with `weight=0`; successful non-padding samples have `weight=1`.
This also handles fewer windows than ranks. Metric consumers must use these
weights to exclude padding and failed reads. The validation executor synchronizes
window availability across DP ranks before packing. The data iterator retains
these empty slots so per-rank round counts remain equal.
Creating and consuming the iterator does not draw from default training RNG.

SHA-256-derived seeds fix history and provide independent timestep, video-noise
and (for Action only) action-noise streams for the loss evaluator. Seeds are independent
of global step, rank, worker and reading order. Each item's `record` contains its
source/window identity, geometry, history, mode and seeds. Action records and
seed inputs retain their existing format. Video identity uses `real_intervals`
and `intervals`, and its geometry contains `latent_block_size`,
`temporal_compression`, `spatial_compression` and `patch_size`; it creates no
Action geometry. The serialized Reader window retains its legacy count fields.
Dataset construction
and iteration do not collect a full file manifest or write validation artifacts.
The Cosmos3 validation executor consumes either stage through VeOmni's evaluation
callback, as described below. Video uses one `video` pass; Action uses its selected
FD/ID/Policy modes. The executor checks each iterator record's mode before
preparing model inputs.

## Periodic validation loss

With `validation.split_ratio` enabled, `CausalCosmos3Trainer` creates a
[`CausalCosmos3Validator`](../../veomni/trainer/causal_cosmos3.py)
and replaces its base trainer's empty evaluation callback with
`CausalCosmos3EvaluateCallback`. The callback inherits VeOmni's existing cadence:

```yaml
train:
  eval_steps: 1000
  eval_epochs: 0
```

Each value set to zero disables that trigger. When a step and epoch trigger
coincide at the same global step, evaluation runs once. Without a held-out
dataset, the trainer keeps the existing callback and training behavior.

Periodic validation and fixed-pack training share the same
[loader builder](../../veomni/data/causal_cosmos3/datasets/pipeline.py#L129).
Each validation pass uses the training
`data.dataloader` worker count, thread count, prefetch factor, persistent workers,
pinning and background prefetch settings. Training workers can remain resident
during validation. The validation loader always preserves order and keeps the
tail. Each worker prepares one assigned window at a time, so different workers
can decode windows in the same pack concurrently.

Within each mode, `data.samples_per_pack` sets the per-rank pack size. The
last pack can be smaller. Gradient accumulation only applies to training.
With token-budget training, validation uses the same `data.max_seq_len`,
`data.dyn_bsz_buffer_size` and greedy packing strategy. Each slot uses the
largest token length across ranks so that all ranks select the same slots
for each forward. Oversized windows run alone.

Each evaluation follows these steps.

1. `EvaluateCallback.on_step_end()` or `on_epoch_end()` calls the Cosmos3 callback.
2. [ValidationDataset](../../veomni/data/causal_cosmos3/datasets/validation.py#L160)
   pads each mode to a multiple of the DP size so all ranks switch modes together.
   `DistributedSampler(shuffle=False)` assigns indices to ranks. The DataLoader
   dispatches each rank's indices to its workers and returns windows in order.
3. The Cosmos3 validator [transfers the current pack](../../veomni/trainer/causal_cosmos3.py#L323)
   with `non_blocking=True`. The condition model encodes raw samples. `fixed_validation_inputs()`
   generates independent seeded timestep and video-noise streams, plus an action
   stream only for Action. Video does not require an action seed or action fields.
   It then calls the existing `sample_sigmas()` and `prepare()` methods. Time
   distributions, shifts, block mapping, masks and model loss weights are shared
   with training. `sample_sigmas(..., generator=...)` accepts an independent
   generator; training retains its original default generator.
4. The current model runtime executes under `torch.no_grad()` and its own
   parallel state and forward context. Validation does not call backward or
   the training postforward reduction that divides by gradient accumulation.
5. Each mode accumulates sample loss sums and counts, reduces them with SUM over
   the model's DP group, and divides once. Rank means are not averaged and no
   cross-mode overall loss is produced.

The per-window loss is the model's weighted `video_loss` for Video, or
`video_loss + action_loss` for Action. Missing required loss fields raise an error
rather than being replaced with zero. FD and ID naturally contribute zero for
their fully conditioned modality. Completely
unsupervised windows are excluded. Valid zero-weight padding samples still run
forward with their loss masks cleared. Multiplying the model's pack mean by
the actual pack size recovers the loss sum. Only supervised real windows count
toward the denominator. Changing pack size can cause small differences in BF16
loss even with identical per-window noise.

If a legacy read returns an empty sample on any rank, all ranks skip that slot
and keep other windows in the pack. Condition preparation errors abort evaluation
on all ranks. A mode with no supervised windows raises an error instead of
reporting a zero mean.

Metrics use `eval/video` for Video, or `eval/fd`, `eval/id` and `eval/policy`
for the selected Action modes:
`loss`, `count`, `unsupervised_count`, `padding_count` and `skipped_count`.
`skipped_count` counts real windows excluded by synchronized empty-slot skips,
including healthy peer windows. Rank 0 writes the logger and
`<checkpoint.output_dir>/validation.jsonl`, with global step, epoch, duration,
configuration and a `validation_id`. The ID describes configuration, seed version
and episode split identity; it does not fingerprint all dataset files. If WandB
is enabled and a run is already initialized, the callback logs `eval/*` with
`eval/global_step` without changing the existing training history step.

Validation restores Python, NumPy, Torch CPU/device RNG, the condition model's
own generators and each existing submodule's training flag in a `finally` block.
FSDP modules are explicitly resharded because evaluation has no backward pass.
The evaluator reuses the current model and leaves optimizer, scheduler and
training dataloader state untouched. A lazily loaded VAE remains in eval mode.
