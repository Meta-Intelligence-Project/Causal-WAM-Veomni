# Causal Cosmos3 independent inference

The [CLI](../../tasks/infer/infer_causal_cosmos3.py) runs a complete trained model
on one device, reusing the native network, action transforms, tokenizer, packing
and Wan VAE. It creates no Trainer, optimizer, training FSDP wrapper or validation
callback. Existing training and validation loss are unchanged.

## Shared offline and server CLI configuration

The offline CLI and [server CLI](../../tasks/client_server/server/server.py) use
the same [argument definitions and override logic](../../tasks/common/causal_cosmos3_args.py).
Explicit CLI values override YAML; omitted options preserve YAML. The pipeline
supplies defaults for missing fields. `--task` also overrides YAML `task`, falling
back to `policy` if neither is supplied.

| Configuration | CLI options (both entry points) |
| --- | --- |
| Device and precision | `--device`, `--dtype`, `--attention-backend` |
| Assets | `--statistics`, `--tokenizer`, `--vae` |
| Timing and positions | `--fps`, `--base-fps`, `--temporal-modality-margin` |
| Sampling budget and seed | `--steps`, `--history`, `--seed` |
| Observation strategy | `--observation-mode streaming\|window` |
| KV cache | `--kv-cache` / `--no-kv-cache` |
| Residual reuse | `--residual-reuse-full-steps 4`, `--residual-reuse-full-steps '[0, 3, 6, 9]'`, or `--residual-reuse-full-steps null` |
| UniPC and CFG | `--shift`, `--guidance`, `--guidance-interval LO HI`, `--normalize-cfg` / `--no-normalize-cfg`, `--negative-prompt` |
| Distilled sampler | `--fixed-step-sigmas SIGMA [SIGMA ...]` sets `sampling.fixed_step_sampler_config` with `sample_type: sde` |

Boolean flags take no value. Residual reuse accepts a positive refresh count, a
quoted list of increasing zero-based indices starting at zero, or `null` to
disable it. The count/indices must fit the effective `steps`. Changing `--steps`
does not automatically rewrite a YAML refresh schedule.

For example, append these flags to either entry point to disable all three
optimizations while preserving the configured observation strategy:

```bash
--residual-reuse-full-steps null --no-kv-cache
```

Structured `source`, `geometry` and `ops_implementation` settings remain in YAML.
Offline dataset/output/mode options and server host/port/adapter options remain
specific to their entry points. Server task is policy; offline also
supports forward dynamics and `all`. NPU graph restrictions still apply: streaming
Policy, NPU with `npu_tnd`, KV enabled, guidance 1 and UniPC.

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
  or future subtask text. This is model-only open-loop feedback, assuming the
  predicted targets are executed; it does not measure environment success.

## Load trained weights

[`CausalCosmos3Pipeline`](../../veomni/models/diffusers/causal_cosmos3/inference.py)
exposes `teacher_forcing(dataset, episode, start, horizon, task=...)` and
`rollout(dataset=... | input_npz=..., horizon=..., task=...)`. It requires the final
trained config, including the shared 55D action/state interfaces. Missing trained
parameters fail. Base-model initialization skip rules are disabled.
The pipeline, block sampling, generation loops and result export share the
single `inference.py` entrypoint, following MiniMax H3's organization. The UniPC
scheduler lives in `cosmos3_core/unipc.py`.

The loader reads the trained model configuration from `config.json` inside
the checkpoint directory for both DCP and native/HF weights. There is no
`model_config` setting in the inference YAML; existing non-null values are
rejected. Users must place the matching trained config beside the weights.
For VeOmni DCP, pass the `model/ckpt/` directory itself and copy the configuration
from that training run before inference:

```bash
cp outputs/robotwin_adjust_bottle_policy_8npu/model_assets/config.json \
  outputs/robotwin_adjust_bottle_policy_8npu/checkpoints/global_step_2300/model/ckpt/config.json
```

The DCP directory must contain:

```text
model/ckpt/
├── config.json
├── .metadata
└── *.distcp
```

```bash
python tasks/infer/infer_causal_cosmos3.py \
  --config /path/to/matching_robotwin_inference.yaml \
  --checkpoint outputs/robotwin_adjust_bottle_policy_8npu/checkpoints/global_step_2300/model/ckpt \
  --mode teacher_forcing --task policy \
  --dataset /path/to/lerobot_v3 --episode 5 --start 0 --max-actions 160 \
  --output outputs/teacher_step2300_episode5
```

The loader detects DCP by its `.metadata` file. A missing `config.json` fails
with the expected path and an instruction to copy the matching training config.
Only model weights are read, without optimizer, scheduler, trainer state or a
distributed process group. Parameter names and shapes must match the complete
native model. The step root and optimizer directory are not inference inputs.
When `.metadata` is absent, the existing safetensors / `.bin` loader is used,
including sharded HF weights. No format argument is needed. The existing
[HF export](checkpoint_conversion.md) remains available.

For legacy Cosmos-framework DCP, run the standalone
[conversion tool](../../scripts/causal_cosmos3/convert_inference_checkpoint.py)
before starting inference:

```bash
bash scripts/causal_cosmos3/server_scripts/server.sh \
  --checkpoint /path/to/hf_weights \
  --config /path/to/matched_server.yaml
```

The config must match the exported weights. There is no search across alternative
config locations and no automatic lookup of the training run from an HF path.

The converter emits shards such as `model-00001.safetensors` and a
`model.safetensors.index.json`. VeOmni's training index loader accepts these
names as well as `model-00001-of-00027.safetensors`; no shard renaming is needed.

Set `vae` to the matching Diffusers VAE directory containing `config.json` and
its model weights, using the existing `AutoencoderKLWan.from_pretrained` loader.
Encoding, normalization, camera layout and RGB resize follow the native training
conventions.

For offline LeRobot/NPZ inference, `concat_view` accepts nullable wrist slots
using the [training camera configuration](causal_cosmos3_training.md).
The head remains required; null wrists occupy black rectangles in the fixed
three-slot canvas. Initial observations retain `camera_presence`, so teacher
forcing and rollout prompts describe the same layout as training. NPZ files
need image arrays only for non-null camera keys. A failed real-camera read
raises an error instead of silently becoming a black slot. The online server's
three-camera request protocol is unchanged.

## Run inference

For policy rollout, the [shell launcher](../../scripts/causal_cosmos3/infer_scripts/infer_action_policy.sh)
runs in an activated `torch_npu`/CANN environment:

```bash
bash scripts/causal_cosmos3/infer_scripts/infer_action_policy.sh \
  --config /path/to/matched_inference.yaml \
  --checkpoint outputs/1130-causal-wam-c2r-500h-from-scratch/checkpoints/global_step_17184 \
  --dataset /path/to/lerobot_v3 --episode 2 --start 0 \
  --prompt "Task instruction" --output outputs/rollout_episode2
```

Match the inference configuration's geometry, cameras, statistics and model
assets to the checkpoint's training run. The default 128-step horizon is not
an architecture limit; pass `--max-actions` to change it. Dataset inputs are
limited to the episode's remaining valid steps. For observation-only NPZ input,
replace `--dataset`, `--episode` and `--start` with `--input-npz` and `--fps`.
The launcher forwards CLI arguments after its defaults, so explicit flags take
precedence. It also accepts `PYTHON_BIN`, `INFERENCE_CONFIG`, `MAX_ACTIONS` and
`OUTPUT_DIR` environment variables. Relative paths resolve from the caller's
working directory.

The [Policy launcher](../../scripts/causal_cosmos3/infer_scripts/infer_action_policy.sh)
follows the training wrappers: run it in an activated torch_npu/CANN environment
from any working directory. It selects physical NPU 0 by default and invokes
the single-process CLI directly, without `torchrun`. Its
[configuration](../../configs/infer/causal_cosmos3_edge_action_policy.yaml) matches
the RoboTwin adjust_bottle run: measured state/action columns, training VAE and
statistics, resolution 256 and concatenated cameras. The preset explicitly sets
`task: policy`; `--task` can override it. Sampling defaults to 10
UniPC steps with [residual reuse](../design/causal_cosmos3_kv_cache.md#optional-residual-reuse),
refreshing the decoder at zero-based steps `[0, 3, 6, 9]`.

```bash
bash scripts/causal_cosmos3/infer_scripts/infer_action_policy.sh

ASCEND_RT_VISIBLE_DEVICES=0 EPISODE=8 OUTPUT_DIR=outputs/policy_step2300_ep8 \
  bash scripts/causal_cosmos3/infer_scripts/infer_action_policy.sh --seed 123
```

Defaults are `teacher_forcing`, `policy`, the step 2300 `model/ckpt` directory
under `outputs/robotwin_adjust_bottle_policy_8npu`, episode 5, start 0, 160 action
steps and output `outputs/causal_cosmos3_action_policy_infer`. Set `PYTHON_BIN`,
`INFER_CONFIG`, `CHECKPOINT_PATH`, `DATASET_ROOT`, `OUTPUT_DIR`, `EPISODE`, `START`,
`MAX_ACTIONS`, `NUM_STEPS`, `HISTORY`, `GUIDANCE` or `SEED` to override these
settings; trailing CLI arguments take precedence. For a different training run,
place its trained `config.json` inside the selected checkpoint directory
and align the data resources. Both DCP and native/HF weight directories are
accepted through `CHECKPOINT_PATH`. Use a new output directory for another run.

The launcher enables the sample-local measured history cache by default.
For the KV baseline comparison below, first set
`sampling.residual_reuse_full_steps: null` in the selected YAML so both runs
evaluate the full decoder at every step. Use `--no-kv-cache` for the uncached run:

```bash
OUTPUT_DIR=outputs/policy_uncached \
  bash scripts/causal_cosmos3/infer_scripts/infer_action_policy.sh \
    --no-kv-cache --residual-reuse-full-steps null
OUTPUT_DIR=outputs/policy_cached \
  bash scripts/causal_cosmos3/infer_scripts/infer_action_policy.sh \
    --kv-cache --residual-reuse-full-steps null
```

Offline caching supports Policy in both teacher forcing and rollout, on a
single process in eval/no-grad mode. `sampling.kv_cache` defaults to `true`.
FD and `--task all` require `--no-kv-cache` or
`sampling.kv_cache: false`; they do not silently fall back to uncached inference.
Observation processing is selected separately with `sampling.observation_mode`
(or `--observation-mode`): `streaming` incrementally encodes observations;
`window` encodes a full or bounded RGB window. Both support KV on/off. The default
is streaming even with `--no-kv-cache`; use `--observation-mode window` to select
the former uncached input strategy. Pipeline target-block noise and active-vector
scheduler updates align random draws across KV settings. Keep observation mode
fixed for a numerical or timing comparison. Different matrix shapes still need
FP32/BF16 tolerance checks; bitwise equality is not promised.

See the [cache contract](../design/causal_cosmos3_kv_cache.md) for ownership,
positions, failure handling and numerical validation.

Edit [the configuration](../../configs/infer/causal_cosmos3_edge_action_policy.yaml) for the
tokenizer, VAE, measured statistics, cameras and device. Its resource paths
refer to the RoboTwin adjust_bottle training run. Keep the exported model's `config.json`
with its weights. Before using the rollout examples below, adapt the source to
the trained action-as-state contract: matching state/target columns and masks,
`target_offset: 1`, and matching physical mappings. The stock RoboTwin preset
uses distinct state/target columns and offset 0, so it cannot be used unchanged
for model-only rollout.

```bash
python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3_edge_action_policy.yaml \
  --checkpoint /path/to/matching_checkpoint \
  --mode teacher_forcing --task all --no-kv-cache --residual-reuse-full-steps null \
  --dataset /path/to/lerobot_v3 --episode 2 --start 0 --max-actions 64 \
  --output outputs/teacher_episode2

python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3_edge_action_policy.yaml \
  --checkpoint /path/to/matching_checkpoint \
  --mode rollout --task policy --no-kv-cache --residual-reuse-full-steps null \
  --dataset /path/to/lerobot_v3 --episode 2 --start 0 --max-actions 366 \
  --output outputs/rollout_episode2

python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3_edge_action_policy.yaml \
  --checkpoint /path/to/matching_checkpoint \
  --mode rollout --task policy --no-kv-cache --residual-reuse-full-steps null \
  --input-npz /path/to/initial_observation.npz --fps 30 --max-actions 64 \
  --output outputs/rollout_npz
```

`--steps`, `--history`, `--seed`, `--guidance`, `--prompt`, `--device`, `--dtype`,
`--attention-backend`, `--guidance-interval LO HI`, `--normalize-cfg` /
`--no-normalize-cfg` and `--fixed-step-sigmas SIGMA ...` override configuration.
The CLI initializes the configured device backend
and selects `device`, such as `npu:0` or `cuda:0`. The default Edge Policy
configuration uses BF16, 10 UniPC steps, guidance 1 and 32 historical video latent
frames, with residual reuse enabled. Training evaluation cadence is separate.

On the same hardware backend, `ops_implementation` should match the training recipe. The NPU example uses
`torch_npu` RoPE and RMSNorm, as in `configs/dit/causal_cosmos3_edge_action.yaml`.
Switching these operations to eager changes BF16 rounding and model predictions.
The low-level `load_trained_model` API accepts the same mapping; without it,
that API retains eager operations for standalone CPU checks.
The CUDA POC server config uses `grouped` attention and eager RoPE/RMSNorm.
Revalidate predictions when moving an NPU checkpoint to CUDA.
See the [server launch instructions](causal_cosmos3_robotwin.md#两端启动).

Sampling extensions use the same block sampler for all three teacher-forcing
tasks and Policy rollout:

| `sampling` option | Behavior |
| --- | --- |
| `guidance_interval: [200, 800]` | Apply CFG only when `200 < timestep < 800`, using model time (`1000 * sigma`). Bounds are strict. Outside this interval use the conditional prediction and skip the unconditional forward. `null` applies CFG at every step when guidance differs from 1. |
| `normalize_cfg: true` | Scale the guided velocity by `min(1, norm(conditional) / (norm(guided) + 1e-8))`. Compute one norm across the active video/action vector; this only reduces magnitude. Default: `false`. |
| `fixed_step_sampler_config` | An explicit `t_list` and `sample_type: sde` select fixed-step distilled sampling. A null/missing value inherits this field from the checkpoint config; otherwise use UniPC. |

For a matching DMD2-distilled checkpoint, the schedule can be stored in its
`config.json` or supplied explicitly:

```yaml
sampling:
  residual_reuse_full_steps: null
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
existing `video` and `action` seeds. Conditions and invalid channels are restored
after every update. Fixed-step quality requires matching distilled weights;
running its code with an ordinary flow-matching checkpoint only checks runtime
compatibility.

## Observation, sampling and feedback contract

For the older 1030 model-only rollout example, state/target both use
`action_unified`, masks use `mask_action`, and `target_offset=1`; `state_unified`
is a zero placeholder. These are POC data settings, not requirements for rollout
feedback. Rollout reads the initial observation, then feeds generated actions
back as state; feedback validation checks channel mappings, masks and statistics
geometry, requiring next-step state targets with complete feedback channels and
rejecting incompatible column offsets or state/action masks. The decoded action
must be meaningful as the next block's state.

The [1104 Piper server config](../../configs/server/causal_cosmos3_server_poc.yaml)
uses measured `state_unified`, `action_unified` targets, `mask_state` and
`target_offset=0`, with real state feedback from the client. Choose the contract
and measured statistics matching the training data and checkpoint. POC XYZ is
in millimeters, joints in radians, grippers in meters and quaternions in xyzw
order; display conversion must not change inputs.

For real Piper runs, `client.save_prediction_video: true` exports the accumulated
prediction video during client cleanup, including Ctrl+C, SIGTERM, stop-file
requests and execution errors. Camera/robot resources and observation recordings
are closed first; the client then drains the active RPC, cancels queued feedback,
and keeps the server connection open for whole-sequence VAE decoding and MP4
download. Allow this cleanup to finish after stopping. The file is saved in the
run directory as `YYYYMMDD_HHMMSS_NN.mp4`; export errors are reported separately
without replacing the original run error. No prediction means no video. Forced
process termination, power loss or an unavailable server cannot guarantee export.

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
Video/action seeds are independent per block. `sample_block(initial_noise=...)`
accepts actual noise tensors for algorithm comparisons across implementations.

Window-mode rollout crops RGB history at complete block boundaries and treats
the new window start as its independent first frame. Streaming uses continuous
positions; its uncached reference retains the complete latent prefix.
Partial final blocks use full geometry and export only valid outputs.
Feedback selects the final valid action before padding. Video is sampled every
`video_stride` actions: 366 actions with stride 4 produce 92 frames, ending at
observation 364, and retain all 366 action outputs. Autonomous generation does
not read future ground truth.

## Online server with real feedback

The [server](../../tasks/client_server/server/server.py) uses the same DCP loader,
action processor and non-KV `sample_block()` as offline inference. It supports
Policy generation with a session-owned streaming VAE. Each block shows a
terminal denoising progress bar with the global block number, completed/total
scheduler steps and estimated remaining time. The same bar is shown in offline
inference; fixed-step sampling uses the checkpoint's actual sigma schedule.
Install the additional
transport dependencies in the inference environment, then launch one process:

```bash
uv pip install -r tasks/client_server/requirements.txt
bash scripts/causal_cosmos3/server_scripts/server.sh \
  --config configs/server/causal_cosmos3_server_robotwin.yaml \
  --checkpoint /path/to/run/checkpoints/global_step_17184 \
  --host 0.0.0.0 --port 8000
```

The [example configuration](../../configs/server/causal_cosmos3_server_robotwin.yaml)
must use the checkpoint's tokenizer, VAE, training statistics, geometry and
action/control FPS. DCP resolves `config.json` from `RUN/model_assets`; HF defaults
to its own directory. Pass `--model-config` for an explicit override in either
case. `max_blocks` (or `--max-blocks`) must
match the training recipe's `candidates.max_blocks`. The default is four blocks
of 32 actions. This is a serving segment policy, not an inferred model limit.
The server derives full within-segment attention history from `max_blocks`;
offline `sampling.history` does not control this server. Only streaming VAE,
non-KV Transformer inference and Policy generation are currently supported.

### Feedback and the 128-step boundary

The [session](../../tasks/client_server/server/session.py) accepts one initial
RGB frame per camera at step 0. Each subsequent request supplies 32 RGB frames
per camera, captured **after** each executed action, and the latest measured
state. It selects endpoints 4, 8, ..., 32 for the VAE. Predicted video and
predicted actions never substitute for real feedback.

Within a segment, the VAE retains its convolution features across requests and
the session retains only measured latents. The Transformer recomputes the whole
segment with native packing and local positions. After predicting four blocks
at steps 0, 32, 64 and 96, the next request at step 128 starts a new segment:

1. Validate the complete 32-step feedback before changing session state.
2. Select the latest image, `O128`, and the corresponding measured `S128`.
3. Clear streaming VAE features/shape and all measured latents; reset the local
   block index to zero. No Transformer KV exists in this implementation.
4. Encode only `O128` as a fresh initial frame and predict actions 129–160.

The old segment's final eight sampled frames are not encoded into the old
history. Prompt, camera geometry, global request revision and environment step
survive the automatic restart. Noise uses the global revision, so segment
restarts do not repeat the same per-block seeds. Step 256 repeats this process.
Explicit reset, disconnect and inference failure also clear VAE and latent
history. An inference failure requires an explicit reset before continuing;
input validation errors leave a healthy session available for corrected input.

### Wire protocol

The server uses binary WebSocket messages with the NumPy-aware MessagePack
[codec](../../tasks/client_server/wire.py). It sends metadata immediately on
connection, including `execute_steps`, `camera_keys`, `segment_steps`, supported
control modes and `kv_cache: false`. One active client owns the model session;
a second connection is closed with code 1013. Reconnection starts a fresh session.

An inference request contains:

| Field | Meaning |
|---|---|
| `prompt` | Nonempty task instruction, required initially; remains fixed until explicit reset. |
| `observation_step` | Integer environment step: 0, 32, 64, ..., including across segment boundaries. |
| `executed_steps` | Exactly 32 after the first response; use the advertised `execute_steps` for other geometry. |
| `obs` | Dictionary of `cam_high`, `cam_left_wrist`, `cam_right_wrist`; each is RGB uint8 `[T,H,W,3]`, with T=1 initially and T=32 subsequently. Initial `[H,W,3]` is also accepted. |
| `state` | Current physical state in the named dictionaries below. |
| `control_mode` | Optional `joint` or `eef`, selected from metadata and fixed until explicit reset. |
| `reset` | Optional true to clear the entire session, including recorded predictions. With no `obs`, acknowledges reset; the next observation must be step 0. |
| `record_video` | Set true together with `reset` to record predicted video until export or explicit reset. Defaults to false. |
| `finish_video` | Send true as a standalone request to export recorded predictions; no observation/state is required. |

Joint state uses `state.joint_action.left_arm`, `right_arm`, `left_gripper` and
`right_gripper`. EEF state uses `state.endpose.left_endpose` and `right_endpose`
as dataset-frame `[x,y,z,qx,qy,qz,qw]`, with grippers in either dictionary.
Supply all channels required by the configured **state** mask, even when only
one execution mode is used. The [adapter](../../tasks/client_server/server/adapter.py)
resolves exact source masks from statistics provenance. If sources have
different masks, supply both `adapter.state_mask` and `adapter.action_mask`
(canonical 55-element masks) in YAML or via `--adapter-config JSON_FILE`.
Default arm DOFs are 6/6; configure them for the robot. Coordinate transforms
between dataset/world/robot frames remain the client's responsibility.

Responses contain physical absolute actions in `action.joint` and/or
`action.eef`; unsupported modes are `null`. Each row is left arm/pose, left
gripper, right arm/pose, right gripper. With 6-DOF arms, joint actions have shape
`[32,14]`; EEF actions have shape `[32,16]`. Execute the chosen mode only.
`observation_step` echoes the input, `revision` counts successful predictions,
`block_index` is zero-based within the segment, and `segment_start_step` is
0, 128, 256, ... under defaults. `context_reset` is true on an automatic
segment restart, not on the first request. Errors return `error` and
`reset_required`. Successful responses also contain `server_timing.infer_ms`;
the first inference response includes `structured_prompt`.

### Prediction video export

The server implements PR #21's recording protocol. Connection metadata includes
`video_decode_mode: whole_sequence` and `prediction_video_fps` (action FPS divided
by `video_stride`). Send `{"reset": true, "prompt": "...", "record_video": true}`
before inference, or include those fields with the initial observation. After
the last prediction, send `{"finish_video": true}`. The response contains:

| Field | Meaning |
|---|---|
| `video_mp4` | Binary H.264 MP4 payload, ready for the caller to write to a file. |
| `video_frames` | Number of frames in that MP4. |
| `video_fps` | Playback FPS, default 30 / 4 = 7.5. |
| `server_timing.infer_ms` | Time spent decoding and exporting this request. |

Recording copies each predicted block's future latents to CPU. It retains one
measured initial latent per segment, separately from live inference history.
Automatic 128-action restarts clear the streaming encoder and measured history
but preserve recorded segments. Export decodes each segment independently, then
drops the initial frame of every segment after the first before concatenation.
The first segment's endpoint is therefore retained once; the next measured
anchor conditions decoding without adding a duplicate timestamp. Under default
geometry, N predicted blocks produce `1 + 8 * N` video frames. These are complete
predictions, including an unexecuted tail if the robot stops partway through its
last block; they are not an execution recording.

Successful export clears recorded latents and disables recording, while leaving
live inference history, encoder state and revision intact. Decode/MP4 failures
retain the recording for retry. Explicit reset, disconnect and inference failure
clear both inference state and recording. Export with no recorded predictions
returns an error. Recording is off by default; CPU storage grows with the number
of recorded blocks, and export temporarily materializes the episode's decoded
pixels. No MP4 remains on the server after its bytes are returned. Normal inference
responses retain actions, prompt and timing; client-side file writing and task
success metrics are outside this server.

A minimal exchange, using real observations supplied by the robot client:

```python
from websockets.sync.client import connect
from tasks.client_server.wire import packb, unpackb

with connect("ws://127.0.0.1:8000", compression=None, max_size=128 * 1024 * 1024, proxy=None) as socket:
    metadata = unpackb(socket.recv())
    socket.send(packb({
        "prompt": "Pick up the bottle.",
        "control_mode": "joint",
        "observation_step": 0,
        "obs": initial_cameras,  # Actual RGB images from the three cameras.
        "state": initial_state,
    }))
    response = unpackb(socket.recv())
    # Execute response["action"]["joint"], recording RGB after every action.
    # Send those frames and the measured endpoint state at observation_step=32.
```

## Artifacts and verification

Each new output directory contains `run.json`, `blocks.jsonl`, `generated.mp4`,
`actions.npz` and `actions.svg`. Arrays contain absolute physical actions, valid
channel masks and action/video timestamps. SVG blue curves are predictions;
orange curves are measured targets when available. Teacher forcing also saves
ground-truth and VAE reconstruction videos and target action arrays. Run metadata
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
Server lifecycle, boundary handling and native tiny-model sampling are covered
by [server tests](../../tests/models/diffusers/test_causal_cosmos3_robotwin.py).
The real WebSocket case requires `tasks/client_server/requirements.txt`;
session tests run independently of those optional transport packages.
Streaming VAE tests cover cache ownership/reset; they do not establish
full-checkpoint numerical equivalence with training's VAE chunk schedule.
KV caching, graph compilation, EMA, multi-device inference and robot/environment
control are outside this implementation.

Graph compilation, EMA, multi-device inference and environment control are
outside this CLI. Environment control uses the separate client/server entry.
Forward dynamics and inverse dynamics teacher forcing currently require `--no-kv-cache`.


## Shared online/offline Policy sampling

`sample_rollout_block` is shared by offline Policy rollout and live serving. Offline
rollout feeds back decoded predicted pixels and the last valid action as state;
live serving feeds back real client observations and measured state. These are
not equivalent evaluations. Offline rollout preserves valid output counts for a partial tail; live feedback requires full blocks.

For streaming model-only rollout, decoded RGB is re-encoded incrementally, with
absolute episode positions and bounded Transformer KV. Decode retains the latent
prefix and decodes the whole generated sequence, so decode cost and CPU latent
storage still grow with horizon. This is not a constant-cost end-to-end rollout.
With `observation_mode=streaming`, the no-KV reference retains the same latent
prefix and absolute positions and recomputes full-pack outputs. With
`observation_mode=window`, both KV settings encode the same bounded RGB window;
KV is rebuilt within each window. Target-block noise is aligned in both cases.
Do not compare different observation modes as if they differed only in KV.


## Observation strategy versus KV switch

```yaml
sampling:
  observation_mode: streaming
  kv_cache: false
  residual_reuse_full_steps: null
```

This retains streaming VAE preprocessing and disables Transformer KV reuse only.
It is a more expensive reference path: the complete encoded prefix is retained
for full-pack recomputation. To use bounded-window input instead, set
`observation_mode: window`; KV on/off is supported there too, but window caches
are rebuilt rather than reused across moving windows. CLI overrides:

```bash
# Same streaming observations, cached versus reference
python tasks/infer/infer_causal_cosmos3.py ... --observation-mode streaming \
  --kv-cache --residual-reuse-full-steps null
python tasks/infer/infer_causal_cosmos3.py ... --observation-mode streaming \
  --no-kv-cache --residual-reuse-full-steps null
```

`blockwise_noise` is an internal sampler option enabled by the pipeline; initial
noise and fixed-step fresh noise are aligned to target rows instead of context
padding. Consequently older revision outputs under the same seed may change.
