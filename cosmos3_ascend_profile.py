"""放在 Cosmos3 仓库根目录，替代 tasks/train_causal_cosmos3.py，保留原配置和参数。
仅用于独立诊断作业。训练会按原配置继续更新、保存。使用新的输出目录和 W&B run。
train.profile.enable=true 时复用 VeOmni 原生 Profiler，按本次启动的相对步数采集，输出到 trace_dir。
此时默认遵循 rank0_only，显式设置 COSMOS_PROFILE_RANKS 可覆盖选卡。原生模式只支持一个窗口并自动解析。
train.profile.enable=false 时沿用独立采集，默认第 29 步预热，第 30～32 步采集所有 rank。
两种模式均在所有 rank 记录前 200 步取数等待，COSMOS_WAIT_STEPS 可调整步数。
所有节点直接写入 train.checkpoint.output_dir 下的 node_<节点编号>，启动脚本通过 OUTPUT_DIR 设置根目录。
COSMOS_PROFILE_RANKS 可设为 local0、逗号分隔的全局 rank、all 或 none。
独立采集支持 COSMOS_PROFILE_STARTS=30,90,150 和 COSMOS_PROFILE_ACTIVE=3。
离线解析用 python cosmos3_ascend_profile.py --analyse /path/to/raw
汇总所有节点用 python cosmos3_ascend_profile.py --summary "$OUTPUT_DIR" > "$OUTPUT_DIR/waits.csv"
"""

import csv
import json
import os
import socket
import sys
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter


def summary(folder):
    groups = defaultdict(dict)
    worlds = set()
    for path in Path(folder).rglob("wait_rank*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            group = groups[row["step"]]
            worlds.add(row["world"])
            if row["rank"] in group:
                raise SystemExit(f"同一步重复 rank，请勿混入其他作业或重复目录 {path}")
            group[row["rank"]] = row
    if len(worlds) != 1:
        raise SystemExit("数据为空或混入多个规模的任务")
    world = worlds.pop()
    out = csv.writer(sys.stdout)
    out.writerow("step,relative,window,ranks,world,rank0_backward_s,wait_p50_s,wait_max_s,slow_rank,host".split(","))
    for step, group in sorted(groups.items()):
        peak = max(group.values(), key=lambda row: row["wait"])
        if len(group) != world:
            print(f"step {step} 只有 {len(group)}/{world} 份数据，最大值仅代表已采集的 rank", file=sys.stderr)
        out.writerow(
            [
                step,
                peak["relative"],
                peak["window"],
                len(group),
                world,
                group.get(0, {}).get("backward"),
                median(r["wait"] for r in group.values()),
                peak["wait"],
                peak["rank"],
                peak["host"],
            ]
        )


def instrument(parent):
    import torch

    from veomni.trainer.callbacks import ProfileTraceCallback, TrainerState

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    host = socket.gethostname()
    limit = int(os.getenv("COSMOS_WAIT_STEPS", "200"))
    if limit < 1:
        raise ValueError("COSMOS_WAIT_STEPS 必须为正整数")

    class RelativeProfileCallback(ProfileTraceCallback):
        relative_step = 0

        def on_step_end(self, state, **kwargs):
            # 仅给 Profiler 传入本次启动的步数。训练、W&B 和 checkpoint 继续使用全局步数。
            self.relative_step += 1
            super().on_step_end(TrainerState(global_step=self.relative_step, epoch=state.epoch), **kwargs)

        def on_train_end(self, state, **kwargs):
            if self.relative_step < self.trainer.args.train.profile.end_step:
                self.profiler.stop()

    class ProfileTrainer(parent):
        _count = 0
        _session = None
        _capture = False

        def _configure_profile(self):
            train = self.base.args.train
            profile = train.profile
            output = Path(train.checkpoint.output_dir).resolve()
            node = os.getenv("NODE_RANK", os.getenv("GROUP_RANK", "0"))
            self._root = output / f"node_{node}"
            self._root.mkdir(exist_ok=True, parents=True)
            self._report = self._root / f"wait_rank{rank}.jsonl"
            if self._report.exists():
                raise FileExistsError(f"请选择新的 OUTPUT_DIR，已有 {self._report}")
            profile.trace_dir = str(self._root / profile.trace_dir)
            os.environ["WANDB_DIR"] = str(output)
            if train.wandb.name:
                train.wandb.name = train.wandb.name.replace(
                    "${PROFILE_RUN_ID}", os.getenv("PROFILE_RUN_ID", output.name)
                )
            self._native = profile.enable
            if self._native:
                self._starts = [profile.start_step]
                self._active = profile.end_step - profile.start_step
                if profile.start_step < 1 or self._active < 1:
                    raise ValueError("需要 1 <= train.profile.start_step < end_step")
                selection = os.getenv("COSMOS_PROFILE_RANKS", "0" if profile.rank0_only else "all")
            else:
                self._starts = sorted(map(int, os.getenv("COSMOS_PROFILE_STARTS", "30").split(",")))
                self._active = int(os.getenv("COSMOS_PROFILE_ACTIVE", "3"))
                if (
                    self._active < 1
                    or self._starts[0] < 2
                    or any(b - a <= self._active for a, b in zip(self._starts, self._starts[1:]))
                ):
                    raise ValueError("步数必须为正，起点至少为 2，每个窗口前需保留 1 步预热")
                selection = os.getenv("COSMOS_PROFILE_RANKS", "all")

            self._enabled = selection != "none"
            if selection == "local0":
                self._selected = int(os.environ["LOCAL_RANK"]) == 0
            elif selection in ("none", "all"):
                self._selected = selection == "all"
            else:
                ranks = set(map(int, selection.split(",")))
                if min(ranks) < 0 or max(ranks) >= world:
                    raise ValueError("全局 rank 超出 WORLD_SIZE")
                self._selected = rank in ranks

            if self._native:
                profile.this_rank = self._selected
                if self._selected:
                    callback = RelativeProfileCallback(self.base)
                    self.base._callbacks[self.base._callbacks.index(self.base.profile_callback)] = callback
                    self.base.profile_callback = callback
            if rank == 0:
                print(
                    f"[cosmos3] native={self._native} ranks={selection} starts={self._starts} "
                    f"active={self._active} waits={self._root} traces={profile.trace_dir if self._native else self._root}",
                    flush=True,
                )

        def train(self):
            self._configure_profile()
            try:
                return super().train()
            finally:
                if self._session is not None:
                    self._session.stop()

        @contextmanager
        def _timed_phase(self, name):
            mark = torch.profiler.record_function("cosmos3::" + name) if self._capture else nullcontext()
            with mark, super()._timed_phase(name):
                if name == "data_wait":
                    begin = perf_counter()
                    yield
                    self._wait += perf_counter() - begin
                else:
                    yield

        def train_step(self, data_iterator):
            i = self._count + 1
            active = self._active
            start = next((s for s in self._starts if s - 1 <= i < s + active), None) if self._enabled else None
            window = "off" if start is None else ("warmup" if i == start - 1 else "active")
            if not self._native and self._selected and window == "warmup" and self._session is None:
                from torch_npu import profiler as prof

                self._session = prof.profile(
                    activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                    schedule=prof.schedule(wait=0, warmup=1, active=active, repeat=1),
                    on_trace_ready=prof.tensorboard_trace_handler(
                        str(self._root / f"window_{start}" / "raw"), analyse_flag=False
                    ),
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                    with_modules=False,
                    experimental_config=prof._ExperimentalConfig(
                        profiler_level=prof.ProfilerLevel.Level1,
                        aic_metrics=prof.AiCMetrics.AiCoreNone,
                        data_simplification=False,
                        export_type=[prof.ExportType.Text],
                    ),
                )
                self._session.start()
            self._capture = self._selected and window == "active"
            self._wait = 0.0
            label = f"cosmos3::global_step_{self.base.state.global_step + 1}"
            # 原生回调会在 train_step 返回前关闭 Profiler，直接使用其 ProfilerStep 区间。
            with torch.profiler.record_function(label) if self._capture and not self._native else nullcontext():
                result = super().train_step(data_iterator)
            self._count = i
            if self._session is not None:
                self._session.step()
                if i == start + active - 1:
                    self._session.stop()
                    self._session = None
            if i <= limit:
                row = dict(
                    rank=rank,
                    host=host,
                    world=world,
                    relative=i,
                    step=self.base.state.global_step,
                    wait=self._wait,
                    window=window,
                    captured=self._capture,
                )
                if rank == 0 and self._record_step_timing:
                    row["backward"] = self.base.step_timing_metrics.get("timing/backward_s")
                with self._report.open("a") as stream:
                    print(json.dumps(row), file=stream)
            return result

    return ProfileTrainer


if __name__ == "__main__":
    if sys.argv[1:2] == ["--summary"]:
        summary(sys.argv[2])
    elif sys.argv[1:2] == ["--analyse"]:
        from torch_npu.profiler.profiler import analyse

        analyse(profiler_path=str(Path(sys.argv[2]).resolve()), max_process_number=2)
    else:
        import tasks.train_causal_cosmos3 as entry

        entry.CausalCosmos3Trainer = instrument(entry.CausalCosmos3Trainer)
        entry.main()
