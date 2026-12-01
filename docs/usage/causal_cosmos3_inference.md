# Causal Cosmos3 independent inference

The [CLI](../../tasks/infer/infer_causal_cosmos3.py) runs a complete trained model
on one NPU, reusing the native network, tokenizer, VAE and action transforms when needed.
Inference uses direct current-block packing
and creates no Trainer, optimizer, training FSDP wrapper or validation
callback. Existing training and validation loss are unchanged.

## Two conditioning modes

- `teacher_forcing`: every block uses measured clean video history and its
  measured state. `forward_dynamics` conditions on measured actions;
  `inverse_dynamics` conditions on measured video; `policy` predicts both.
  `--task all` runs all three separately. Predictions are saved, while the next
  block again uses ground truth. This is a preview under measured conditions.
- `rollout`: Policy starts with exactly one image/state observation. Generated
  RGB uint8 pixels are decoded and re-encoded through the VAE for history.
  The last valid absolute action becomes the next block's state. The reader
  requests one state row and one timestamp per camera, without future targets
  or future subtask text. Dataset and NPZ inputs both retain the requested
  generation horizon, independently of episode length; the initial frame may
  be the last observation in the episode. This is model-only open-loop feedback, assuming the
  predicted targets are executed; it does not measure environment success.

## Load trained weights

[`CausalCosmos3Pipeline`](../../veomni/models/diffusers/causal_cosmos3/inference.py)
exposes `teacher_forcing(dataset, episode, start, horizon, task=...)` and
`rollout(dataset=... | input_npz=..., horizon=..., ...)`. It requires the final
trained config. Action tasks require the shared 55D action/state interfaces;
`task: video` also accepts a complete video-only checkpoint and needs no action statistics. Missing trained
parameters fail. Base-model initialization skip rules are disabled.
The pipeline, block sampling, generation loops and result export share the
single `inference.py` entrypoint, following MiniMax H3's organization. The UniPC
scheduler lives in `cosmos3_core/unipc.py`.

For VeOmni DCP, use the existing [HF export](checkpoint_conversion.md), retaining
its matching model assets. For legacy Cosmos-framework DCP, run the standalone
[conversion tool](../../scripts/causal_cosmos3/convert_inference_checkpoint.py)
before starting inference:

```bash
python scripts/causal_cosmos3/convert_inference_checkpoint.py \
  --checkpoint /path/to/cosmos/checkpoints/iter_000001000 \
  --model-config configs/model_configs/causal_cosmos3/causal_cosmos3_edge.json \
  --output outputs/poc_iter_1000_hf
```

The converter reads the run's `config.yaml` with a primitive YAML loader;
`--training-config` overrides its location. It combines the architecture with
trained action/state dimensions, checks every name and shape, and exports model
tensors in bounded safetensors shards. It never opens optimizer/trainer state.
`conversion_report.json` records source identity, mappings, shapes, dtypes and
dtype conversion errors. The destination must be new; source files are retained.
All legacy metadata compatibility and parameter mapping live in this tool.
The inference package loads the resulting complete native/HF checkpoint and
does not import or run the converter.

Set `vae` to the matching Diffusers VAE directory containing `config.json` and
its model weights, using the existing `AutoencoderKLWan.from_pretrained` loader.
Encoding, normalization, camera layout and RGB resize follow the native training
conventions.

## Run inference

Edit [the configuration](../../configs/infer/causal_cosmos3.yaml) for the
tokenizer, VAE, measured statistics, cameras and device. Its resource paths
refer to the authorized 1030 POC example. Keep the exported model's `config.json`
with its weights.

```bash
python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3.yaml \
  --checkpoint outputs/poc_iter_1000_hf \
  --mode teacher_forcing --task all \
  --dataset /path/to/lerobot_v3 --episode 2 --start 0 --max-actions 64 \
  --output outputs/teacher_episode2

python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3.yaml \
  --checkpoint outputs/poc_iter_1000_hf \
  --mode rollout --task policy \
  --dataset /path/to/lerobot_v3 --episode 2 --start 0 --max-actions 366 \
  --output outputs/rollout_episode2

python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3.yaml \
  --checkpoint outputs/poc_iter_1000_hf \
  --mode rollout --task policy \
  --input-npz /path/to/initial_observation.npz --fps 30 --max-actions 64 \
  --output outputs/rollout_npz
```

`--steps`, `--history`, `--seed`, `--guidance`, `--prompt`, `--device`, `--dtype`,
`--attention-backend`, `--guidance-interval LO HI`, `--normalize-cfg` /
`--no-normalize-cfg` and `--fixed-step-sigmas SIGMA ...` override configuration.
The CLI always initializes NPU
and selects the configured `device`, such as `npu:0`. Defaults are BF16, 20 UniPC
steps, guidance 1 and 32 history latent frames. Training evaluation cadence is separate.

`ops_implementation` must match the training recipe. The NPU example uses
`torch_npu` RoPE and RMSNorm, as in `configs/dit/causal_cosmos3_edge_action.yaml`.
Switching these operations to eager changes BF16 rounding and model predictions.
The low-level `load_trained_model` API accepts the same mapping; without it,
that API retains eager operations for standalone CPU checks.

Sampling extensions use the same block sampler for video and action tasks:

| `sampling` option | Behavior |
| --- | --- |
| `guidance_interval: [200, 800]` | Apply CFG only when `200 < timestep < 800`, using model time (`1000 * sigma`). Bounds are strict. Outside this interval use the conditional prediction and skip the unconditional forward. `null` applies CFG at every step when guidance differs from 1. |
| `normalize_cfg: true` | Scale the guided velocity by `min(1, norm(conditional) / (norm(guided) + 1e-8))`. Compute one norm across the active video/action vector; this only reduces magnitude. Default: `false`. |
| `fixed_step_sampler_config` | An explicit `t_list` and `sample_type: sde` select fixed-step distilled sampling. A null/missing value inherits this field from the checkpoint config; otherwise use UniPC. |

For a matching DMD2-distilled checkpoint, the schedule can be stored in its
`config.json` or supplied explicitly:

```yaml
sampling:
  fixed_step_sampler_config:
    t_list: [0.999, 0.75, 0.5, 0.25]
    sample_type: sde
```

The [fixed-step sampler](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/fixed_step.py)
appends a final zero, predicts `x0 = x_sigma - sigma * velocity`, then draws fresh
noise to construct the next sigma state. `steps` and `shift` do not change this
schedule. The pipeline follows the source distilled entry by resolving guidance
to 1 and exporting that effective setting in `run.json`. The standalone legacy
checkpoint converter preserves the distilled schedule metadata.

Initial video/action noise and fixed-step re-noising use separate block-local
Generators. Fixed-step block records include a `sampler` seed as well as the
`video` and/or `action` seeds for the modalities actually sampled. Conditions and invalid channels are restored
after every update. Fixed-step quality requires matching distilled weights;
running its code with an ordinary flow-matching checkpoint only checks runtime
compatibility.

## Observation, sampling and feedback contract

For the POC, state/target both use `action_unified`, masks use `mask_action`, and
`target_offset=1`. `state_unified` is a zero placeholder. Targets must represent
next-step state with complete feedback channels. Initial-observation readers reject incompatible
column offsets and state/action masks. Use measured
training statistics. POC XYZ is in millimeters, joints in radians, grippers in
meters and quaternions in xyzw order; display conversion must not change inputs.
Unit labels are optional metadata. Inference does not validate a unit whitelist
or convert physical units; input values and normalization statistics must use
the same conventions as training. Agibot grippers can retain their native scale.

Episode `source_fps` overrides in `meta/episodes.jsonl` are read just as during
training. They control prompt FPS and mRoPE spacing; storage FPS still determines
which video frames are decoded. Initial NPZ inputs use the explicit FPS instead.

An initial NPZ contains physical floating-point `state[55]`, RGB/HWC uint8 camera
arrays and a nonempty `prompt` (or `--prompt`). `npz_cameras` maps camera names.
Supply `state_mask[55]` and `action_mask[55]` for a custom robot; the documented
Piper schema also supports its fixed valid channel layout. `metadata_json` may
describe RGB/HWC layout and robot. NPZ requires explicit FPS and horizon.

Only current-block unknown regions are sampled. Observed video, conditioned
actions and invalid channels remain fixed. Video/action use the same block-time
mapping; condition times are zero. UniPC updates FP32 state with a deterministic
steps/shift schedule. CFG changes text while retaining physical conditions.
The current native training recipe has no explicit caption dropout, so guidance
above 1 requires checking that the checkpoint learned unconditional text inputs.
Video/action seeds are independent per block. `sample_block(model, block, initial_noise=...)`
accepts **current-block** noise tensors for algorithm comparisons. It returns
current-block `video_latents` and, for action modes, `action`. It no longer accepts
or returns a complete-window sampling state. Changing noise tensor sizes changes
the random draws relative to the previous implementation, including fixed-step
SDE re-noising; equal seeds alone do not imply old/new pixel equality.

History is cropped at complete block boundaries, retaining an independent first
frame. Partial final blocks use full geometry and export only valid outputs.
Feedback selects the final valid action before padding. Video is sampled every
`video_stride` actions: 366 actions with stride 4 produce 92 frames, ending at
observation 364, and retain all 366 action outputs. Autonomous generation does
not read future ground truth.

## Direct inference layout

[`InferenceBlock` and `pack_inference_inputs()`](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/inference_packing.py)
express the fixed history and current block separately:

```text
Action tasks: [Text | Clean history | Current video | Current action | Current state]
Pure video:   [Text | Clean history | Current video]
```

The initial image occurs once, in Clean history. The packer directly registers
these segments, with original frame/block IDs and FP32 RoPE coordinates. It does
not build a complete training pack and then prune it. The optional `ActionBlock`
carries the action step count, current state, channel masks and original
step/anchor indexes. `video_shape` describes the current latent dimensions.
Only IDM supplies `video_condition`; only FD supplies `action_condition`.
Policy and pure video supply dimensions, without placeholder target tensors.
The packer returns model inputs and spans locating the current predictions.

`prepare_inference_block(sample, index)` adapts an encoded teacher-forcing window
to this interface. The caller supplies measured history for teacher forcing and
generated pixel history for rollout. Policy samples video and action; IDM fixes
current video and samples only action; FD fixes current action and samples only
video. Pure video has no action/state payloads or placeholder tokens.

The block carries an explicit `mode`. It determines the solver layout directly:
Policy `[video | action]`, IDM `[action]`, and FD / pure video `[video]`. Action
entries include only valid feature channels. The sampler does not infer the task
from condition masks. The packer also uses `mode` to set fixed-modality roles
and zero timesteps; inference has no condition-index lists.

Policy and pure-video rollout encode only observed/generated historical pixels.
Policy normalizes just the current state anchor and constructs `InferenceBlock`
directly, without synthesizing action targets or encoding zero future pixels.
The rollout records `input_pixel_frames` and `latent_shape` describe this encoded
history. For VAE decoding, the caller joins history latents with the completed
current block; this decode context is separate
from the solver state. Training packing and attention visibility are unchanged.
All prior Clean latents in the existing window are retained because their hidden
representations can depend on older Clean latents across layers. History KV
caching is a separate future optimization.

## Pure video inference

Use [the video configuration](../../configs/infer/causal_cosmos3_video.yaml) with
`--task video`. It requires no `statistics`, robot columns, state or action masks.
`video_geometry.latent_frames_per_block` controls the block length directly;
`temporal_compression` converts it to decoded frames. `video_stride` samples the
source frames, so output FPS is source FPS divided by this stride.

```bash
python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3_video.yaml \
  --checkpoint /path/to/complete_video_checkpoint \
  --mode rollout --task video \
  --input-npz /path/to/images_and_prompt.npz --fps 30 --max-frames 32 \
  --output outputs/video_rollout

python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3_video.yaml \
  --checkpoint /path/to/complete_video_checkpoint \
  --mode teacher_forcing --task video \
  --dataset /path/to/lerobot_v3 --episode 2 --max-frames 32 \
  --output outputs/video_teacher
```

The NPZ uses the same camera mapping, RGB/HWC uint8 arrays, native resize and
prompt convention as action inference, but contains no required robot fields.
Dataset readers request only timestamps, task metadata and camera video.
`--max-frames` counts **new decoded frames after the initial image**. Teacher
forcing is limited by measured episode length; rollout retains the requested
length and only reads its initial frame from the dataset. The Python pipeline's `horizon`
continues to count source-frame intervals, so the CLI multiplies `--max-frames`
by `video_stride`. `--task all` retains its existing three action tasks.

Pure-video teacher forcing uses measured history. Pure-video rollout encodes
only past pixels, creates a current target from the video geometry, and feeds
back generated pixels without action-as-state feedback. Match VAE compression,
patch size and operator implementations to the trained checkpoint.

## Artifacts and verification

Each new output directory contains `run.json`, `blocks.jsonl`, `generated.mp4`,
`actions.npz` and `actions.svg`. Arrays contain absolute physical actions, valid
channel masks and action/video timestamps. SVG blue curves are predictions;
orange curves are measured targets when available. Teacher forcing also saves
ground-truth and VAE reconstruction videos and target action arrays. Pure-video
runs replace the action artifacts with `video.npz` containing video timestamps. Run metadata
records effective configuration, checkpoint and input semantics. Block records
include anchors, feedback state, seeds, history, valid lengths, actual latent
shapes and temporal padding.

Native VeOmni buckets, resize and padding are preserved. Different reference
preprocessing can change latent shape, noise and final pixels despite equal
seeds. Compare algorithms using common prepared tensors/noise, and record each
native pipeline's geometry for end-to-end comparisons. The POC checkpoint used
no held-out split, so these examples are training-data replay.

Regression coverage is in
[`test_causal_cosmos3_inference.py`](../../tests/models/diffusers/test_causal_cosmos3_inference.py)
and the inference cases in
[`test_causal_cosmos3_pipeline.py`](../../tests/data/test_causal_cosmos3_pipeline.py).
CPU and tiny-model checks establish contracts. NPU regression coverage also
compares training and inference BF16 predictions with their configured operations.
Full-checkpoint hardware acceptance records are kept in
`dev-docs/causal_cosmos3_train_infer_audit_20261028/` in the surrounding workspace.
KV caching, graph compilation, EMA, multi-device inference
and environment control are outside this implementation.
