"""Check monitor.py on real hardware by making one rank slow on purpose.

Put this file next to monitor.py. It trains a tiny model with DDP, so it needs no
data and does not touch your training code.

    One node, 8 GPUs:
        torchrun --nproc_per_node=8 smoke_test_monitor.py

    Two nodes, 8 GPUs each (run on both, with --node_rank=0 and then 1):
        torchrun --nnodes=2 --node_rank=0 --nproc_per_node=8 \\
            --master_addr=node01 --master_port=29500 smoke_test_monitor.py

    Also test the HardwareSampler thread:
        add  --hardware

    No GPU, just to check that it runs:
        CUDA_VISIBLE_DEVICES="" torchrun --nproc_per_node=4 smoke_test_monitor.py

    A really slow GPU (needs sudo; only on a node nobody else is using):
        sudo nvidia-smi -i 7 -lgc 900,900     # hold GPU 7 at about 900 MHz
        torchrun --nproc_per_node=8 smoke_test_monitor.py
        sudo nvidia-smi -i 7 -rgc             # ALWAYS undo it afterwards
        Section 1 should then say probe_s was flagged, and a STRAGGLER line
        should show GPU 7's UUID (compare with nvidia-smi -L).

The last rank is the one slowed down. Exit code is 0 if every check passes.
"""
import argparse
import logging
import math
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import monitor as M

STEPS_PER_WINDOW = 10


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hardware", action="store_true", help="also test HardwareSampler")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="    %(message)s")

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        torch.set_num_threads(1)
    # Short timeout: a hang becomes an error in minutes instead of blocking.
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=3))
    rank, world = dist.get_rank(), dist.get_world_size()
    if world < 2:
        raise SystemExit("Needs at least 2 processes: there is nothing to compare with 1.")
    bad = world - 1
    dev = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")

    results = []

    def check(name: str, ok: bool, detail: str = ""):
        """Pass only if it holds on every rank."""
        t = torch.tensor([int(ok)], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        results.append(bool(t.item()))
        if rank == 0:
            print(f"  [{'PASS' if t.item() else 'FAIL'}] {name} {detail}", flush=True)

    width = 2048 if cuda else 128
    net = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.ReLU(), torch.nn.Linear(width, width))
    model = DDP(net.to(dev), device_ids=[dev.index] if cuda else None)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)

    timings, steps = M.Timings(), M.StepTimeTracker(skip_first=2)
    spans = M.CudaSpanTimer(["forward", "backward"])
    probe = M.StragglerProbe() if cuda else M.StragglerProbe(size=256)
    reporter = M.RankReporter(
        {"data_s": 0.05, "forward_s": 0.005, "lateness_s": 0.02, "probe_s": 0.0},
        context=M.HW_CONTEXT if args.hardware else ())
    hardware = M.HardwareSampler(interval_s=0.2) if args.hardware else None

    def window(data_delay: float = 0.0):
        """Train for one window; the last step reports. Returns metrics, overhead."""
        for i in range(STEPS_PER_WINDOW):
            t_step = time.perf_counter()
            time.sleep(0.002 + data_delay)  # stands in for next(loader)
            x = torch.randn(256, width, device=dev)
            timings.data_loading += time.perf_counter() - t_step

            log_step = i == STEPS_PER_WINDOW - 1
            t0 = time.perf_counter()
            p = probe.run() if log_step else {}
            overhead = time.perf_counter() - t0

            t0 = time.perf_counter()
            with spans.span("forward"):
                loss = model(x).square().mean()
            with spans.span("backward"):
                loss.backward()
            opt.step()
            opt.zero_grad()
            timings.forward_backward += time.perf_counter() - t0
            if not log_step:
                steps.update(time.perf_counter() - t_step)

        t0 = time.perf_counter()
        t, s = timings.get_stats(), spans.collect()
        hw = hardware.get_stats() if hardware else {}
        m = {**t, **s, **hw, **steps.get_stats(), **M.torch_memory_stats()}
        m.update(reporter.report({
            "data_s": t["window/data_loading"], "forward_s": s["gpu_time_mean/forward"], **p,
        }, step=0, context=hw))
        return m, overhead + time.perf_counter() - t0

    def title(text: str):
        if rank == 0:
            print(f"\n{text}", flush=True)

    who = M.rank_identity()
    title(f"{world} ranks, backend={dist.get_backend()}, rank 0 on {who['host']} {who['gpu_uuid']}")
    window()  # warm-up, not checked

    title("1. Healthy run")
    m, overhead = window()
    for key in ("data_s", "lateness_s", "probe_s"):
        check(f"all ranks report {key}", m[f"ranks/{key}_reporting"] == world)
    check("step times recorded", math.isfinite(m["step/p50_s"]))
    if cuda:
        check("this rank's GPU UUID is known", str(who["gpu_uuid"]).startswith(("GPU-", "MIG-")))
        check("each rank has its own GPU", len({(i["host"], i["gpu_uuid"]) for i in reporter.identities}) == world)
        check("GPU span times recorded", m["ranks/forward_s_reporting"] == world)
        check("PyTorch memory recorded", m["allocated_gb"] > 0)
    if rank == 0:
        flagged = {k: int(m[f"ranks/{k}_slow_ranks"]) for k in reporter.keys if m[f"ranks/{k}_slow_ranks"]}
        print(f"  [INFO] flagged while healthy: {flagged or 'none'} (often seen here = raise that threshold)")
        print(f"  [INFO] monitoring cost: {overhead * 1000:.1f} ms per log step")
        print(f"  [INFO] probe_s median {m['ranks/probe_s_median']:.4f}, max {m['ranks/probe_s_max']:.4f}")

    title(f"2. Slow data loading on rank {bad} (expect data_s and lateness_s)")
    m, _ = window(data_delay=0.1 if rank == bad else 0.0)
    for key in ("data_s", "lateness_s"):
        check(f"{key} blames rank {bad}", m[f"ranks/{key}_max_rank"] == bad and m[f"ranks/{key}_slow_ranks"] >= 1)

    title(f"3. Slow GPU on rank {bad} (expect probe_s)")
    # Simulated: this rank does 3x the probe work. For a real slow GPU, see the
    # nvidia-smi steps at the top of this file.
    if rank == bad:
        probe.iters *= 3
    m, _ = window()
    if rank == bad:
        probe.iters //= 3
    check(f"probe_s blames rank {bad}", m["ranks/probe_s_max_rank"] == bad and m["ranks/probe_s_slow_ranks"] >= 1)

    title("4. A rank that cannot measure something must not hang the job")
    out = reporter.report({} if rank == bad else {"data_s": 0.1}, step=0)
    check("missing value handled", out["ranks/data_s_reporting"] == world - 1)

    if hardware:
        title("5. HardwareSampler thread")
        time.sleep(1.0)
        hw = hardware.get_stats()
        check("samples collected", hw["hw/samples"] >= 1)
        check("host memory read", math.isfinite(hw["hw/host_ram_avail_gb_mean"]))
        if cuda:
            check("GPU clock and power read",
                  math.isfinite(hw["hw/sm_clock_mhz_mean"]) and math.isfinite(hw["hw/power_w_mean"]))
        if rank == 0:
            missing = sorted({k for k, v in hw.items() if math.isnan(v)})
            print(f"  [INFO] not available on this machine: {', '.join(missing) or 'nothing'}")
        hardware.close()

    if rank == 0:
        print(f"\n{'ALL PASSED' if all(results) else 'FAILED'}: {sum(results)}/{len(results)} checks", flush=True)
    dist.destroy_process_group()
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
