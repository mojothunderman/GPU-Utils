"""Training-loop monitoring: phase times, GPU spans, and per-rank straggler reports.

WHAT THIS FILE IS FOR
=====================
It answers: "Training is slow. Which part of the step, on which GPU, and when?"

HARDWARE METRICS: PICK ONE
==========================
Hardware metrics are clocks, power, throttling, XID, ECC, NVLink, PCIe, network
and host CPU.

Preferred: dcgm-exporter and node_exporter through Prometheus. They run outside
the training process, so they keep recording after a crash, and they cover idle
nodes too. No code links them to this file. You match them by the host, GPU UUID
and UTC time window in each STRAGGLER log line.

Fallback: HardwareSampler in this file, for nodes where those services cannot
run. A background thread in each rank reads its own GPU and host about once per
second. It stops when the training process dies, so give it a log_dir: the
readings up to that moment are then on disk. It needs ``pip install
nvidia-ml-py`` for the GPU readings. Do not run it if you have Prometheus.

TERMS
=====
rank        One training process, normally driving one GPU.
collective  An operation that every rank must join, such as all_reduce. If one
            rank skips it, the others wait forever and the job hangs.
straggler   A rank slower than the rest. Synchronous training waits for the
            slowest rank, so one straggler slows the whole job.
window      The time since the previous log step.
drain       Wait until the GPU has finished all work queued so far. PyTorch
            queues GPU work and returns at once, so a CPU clock is only
            accurate for GPU work if the GPU is drained first.
NaN         "Not measured", as opposed to 0, which means "measured as zero".

WHAT IS IN HERE
===============
Timings             CPU stopwatch per training phase         local to one rank
CudaSpanTimer       GPU-side time for named code sections    local to one rank
StepTimeTracker     Distribution of recent step times        local to one rank
torch_memory_stats  PyTorch GPU memory allocator state       local to one rank
estimate_mfu        Fraction of peak FLOPs actually used     local to one rank
HardwareSampler     Fallback GPU, network and host readings  local to one rank
StragglerProbe      Arrival delay and GPU speed test         COLLECTIVE
RankReporter        Compares ranks and names slow ones       COLLECTIVE

METRIC GLOSSARY
===============
All times are in seconds. "Local" metrics describe only the rank that made them.

Phase times, from Timings (local). <phase> is a field such as data_loading.
  cum/<phase>            Total since training began, including time restored
                         from a checkpoint.
  ratio/<phase>          Share of all recorded time, 0 to 1. Barely moves late in
                         a long run, so do not use it to spot a new slowdown.
  window/<phase>         Time spent in this window, summed over its steps.
  window_ratio/<phase>   Share of this window's recorded time, 0 to 1.
                         Look here first when training suddenly slows down.

GPU spans, from CudaSpanTimer (local)
  gpu_time/<span>        Total for spans that finished in this window.
  gpu_time_mean/<span>   Average per span. Use this one to compare ranks. NaN if
                         no span finished.

Step times, from StepTimeTracker (local; last 100 recorded steps by default)
  step/mean_s            Average step time.
  step/p50_s             Median: a typical step.
  step/p95_s             95% of steps were this fast or faster.
  step/max_s             Slowest step.
  step/cv                Standard deviation / mean. 0 means perfectly steady.
  step/max_over_mean     Slowest step / average. High means occasional spikes.
  High p95 with normal p50 means spikes. Both high means uniformly slow.

PyTorch memory, from torch_memory_stats (local; GiB unless noted)
  allocated_gb           Peak memory held by live tensors.
  active_gb              Peak memory in blocks that are in use or not yet safe
                         to reuse.
  reserved_gb            Peak memory PyTorch took from the GPU, including its
                         cache. Closest to what nvidia-smi shows.
  cached_free_gb         Memory cached now but not used by a tensor. Large
                         values are normal between steps.
  inactive_split_gb      Free pieces of partly used blocks. Growth over time
                         suggests fragmentation.
  num_alloc_retries      Count: allocations that failed at first, so PyTorch
                         flushed its cache and retried. Rising means memory is
                         tight, and it costs time.
  num_ooms               Count: out-of-memory errors raised.

Rank comparison, from RankReporter (same values on every rank)
<key> is a placeholder for the name of the measurement being compared. You choose
the keys when you create RankReporter. The USAGE section below uses these four:
  data_s       Time this rank spent loading data in the window.
  forward_s    Average GPU time of the forward pass.
  lateness_s   How much later than the first rank this rank reached the sync
               point. 0 means it was first.
  probe_s      Time for a fixed local GPU workload. Higher means a slower GPU.

So <key> = data_s gives ranks/data_s_min, ranks/data_s_median and so on. Example
with 4 ranks that spent 0.10, 0.10, 0.30 and 0.10 s loading data:
  ranks/data_s_min = 0.10       ranks/data_s_max_rank = 2    (ranks start at 0)
  ranks/data_s_median = 0.10    ranks/data_s_slow_ranks = 1
  ranks/data_s_max = 0.30       ranks/data_s_reporting = 4
Rank 2 is the straggler: it took three times as long as the others.

What each one means:
  ranks/<key>_min, _median, _max   Spread of <key> across ranks.
  ranks/<key>_max_rank             Rank with the highest (worst) value. There is
                                   ALWAYS one, even in a healthy run; -1 means no
                                   rank reported.
  ranks/<key>_slow_ranks           How many ranks passed the straggler
                                   thresholds. This is the one to alert on.
  ranks/<key>_reporting            How many ranks sent a value. Below the
                                   expected count means a measurement is missing.

Hardware, from HardwareSampler (local; only if you use the fallback). NaN means
this machine does not support or could not give the reading.
  For each <reading> below, _min, _mean and _max over the window's samples:
  hw/gpu_util_pct        Percent of time ANY kernel ran. 100 does not mean the GPU
                         is well used; DCGM's SM-active metric is better.
  hw/sm_clock_mhz        Compute clock. A low value under load means a slow GPU.
  hw/mem_clock_mhz       Memory clock.
  hw/power_w             Power draw.
  hw/temp_c              GPU core temperature.
  hw/pcie_tx_mb_s, hw/pcie_rx_mb_s   PCIe traffic from and to the GPU. Each
                         reading covers only 20 ms, so treat it as a rough guide.
  hw/host_cpu_pct        CPU use across the whole machine.
  hw/host_iowait_pct     CPU time idle while waiting for disk or network storage.
  hw/host_ram_avail_gb   Host memory still available (GiB).

  Single values:
  hw/throttle_<why>_frac Share of samples, 0 to 1, where clocks were held back:
                           sw_power_cap    at its power limit. Often normal under
                                           full load.
                           sw_thermal, hw_thermal   too hot.
                           hw_slowdown, hw_power_brake   hardware protection.
  hw/throttle_bad_frac   Share of samples with any reason except sw_power_cap.
                         Should be 0. Alert on this one.
  hw/nvlink_active_links NVLink links up. A drop during a run is a fault.
  hw/ib_tx_gb_s, hw/ib_rx_gb_s   InfiniBand/RoCE RDMA traffic for the whole host,
                         in gigabytes per second.

  Counts since the previous log step. Anything above 0 deserves a look:
  hw/xid_new             GPU driver errors. hw/xid_last is the latest code, or -1.
  hw/ecc_uncorrected_new Memory errors that corrupted data.
  hw/ecc_corrected_new   Memory errors that were repaired. A few are normal.
  hw/nvlink_errors_new   NVLink replays, recoveries and CRC errors.
  hw/ib_errors_new       InfiniBand/RoCE link errors.
  hw/ib_xmit_wait_new    Ticks a port had data but could not send it: congestion.
                         Compare with a healthy run; it is rarely 0.

  Health of the sampler itself:
  hw/samples             Samples in this window.
  hw/sample_age_s        Seconds since the last sample. Far above the interval
                         means the thread is stuck, often because the driver is.

HOW TO READ A STRAGGLER
=======================
  data_s slow                  Input loading: storage, data workers or CPU.
  lateness_s slow, data_s ok   Something else on the host, such as CPU
                               contention or checkpoint writing.
  probe_s slow                 The GPU itself. Check its clocks, power and
                               temperature in Prometheus, or in the hw/ values
                               on the log line if you use HardwareSampler.
  only forward_s slow          Uneven batches, or GPU memory bandwidth.
  nothing slow, steps slow     Every rank is slow, or it is the network. With
                               expert parallelism (MoE) it can also be uneven
                               expert load, which nothing here measures.

With FSDP or expert parallelism the forward pass contains communication, so
forward_s also includes waiting for other ranks. Rely on probe_s and lateness_s.

USAGE
=====
Every rank must make the same calls at the same steps::

    # Create these after init_process_group() and after setting the CUDA device.
    timings = Timings()
    spans = CudaSpanTimer(["forward", "backward"])
    steps = StepTimeTracker()
    probe = StragglerProbe()
    # key -> smallest gap over the median, in seconds, worth reporting.
    # These are starting guesses. Tune them on a run you know is healthy.
    reporter = RankReporter({
        "data_s": 0.05, "forward_s": 0.005, "lateness_s": 0.02, "probe_s": 0.0,
    }, context=HW_CONTEXT)  # leave context out if you do not use HardwareSampler
    # Fallback only. Use a local disk: about 40 MB per rank per day at 1 s.
    hardware = HardwareSampler(interval_s=1.0, log_dir="/local/hw_logs")

    for step in range(num_steps):
        t_step = t0 = time.perf_counter()
        batch = next(loader)
        timings.data_loading += time.perf_counter() - t0

        log_step = step % log_every == 0
        p = probe.run() if log_step else {}  # after data loading, before forward

        with spans.span("forward"):
            loss = model(batch)
        with spans.span("backward"):
            loss.backward()
        ...  # optimizer etc.; add to the other Timings fields the same way
        if not log_step:  # keep probe overhead out of the step times
            steps.update(time.perf_counter() - t_step)

        if log_step:  # NOT "if rank == 0": report() is a collective
            t, s, hw = timings.get_stats(), spans.collect(), hardware.get_stats()
            metrics = {**t, **s, **hw, **steps.get_stats(), **torch_memory_stats()}
            metrics.update(reporter.report({
                "data_s": t["window/data_loading"],
                "forward_s": s["gpu_time_mean/forward"],
                **p,
            }, step=step, context=hw))
            # Sending `metrics` to W&B, TensorBoard etc. can be rank 0 only, but
            # then the local metrics, hw/ included, describe only rank 0.
    hardware.close()
"""
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import json
import logging
import math
import os
import socket
import statistics
import threading
import time

import torch
import torch.distributed as dist

try:
    import pynvml  # only HardwareSampler uses it; the package is nvidia-ml-py
except ImportError:
    pynvml = None

logger = logging.getLogger(__name__)

GIB = 1024**3
NAN = float("nan")


# ---- distributed helpers --------------------------------------------------

def _distributed() -> bool:
    """True if this is a multi-process run. Everything also works without one."""
    return dist.is_available() and dist.is_initialized()


def _collective_device() -> torch.device:
    """Where tensors must live to be sent between ranks.

    The NCCL backend only handles GPU tensors. Gloo, used for CPU runs and
    tests, works with CPU tensors.
    """
    if "nccl" in str(dist.get_backend()):
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _drain():
    """Wait for all queued GPU work on this rank."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def rank_identity() -> Dict[str, object]:
    """Labels that match this rank to its Prometheus series.

    rank        Unique across the whole job.
    local_rank  Position within this node, set by torchrun. -1 if not set.
    host        Hostname.
    gpu_uuid    The GPU's permanent ID. Use it rather than an index: GPU index 0
                can mean different cards to CUDA and to DCGM.
    """
    uuid = "none"
    if torch.cuda.is_available():
        # Asks CUDA for the UUID, so it is right under CUDA_VISIBLE_DEVICES.
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        # Older PyTorch versions do not expose uuid; report "unknown" there.
        uuid = str(getattr(props, "uuid", "unknown"))
        # PyTorch omits the "GPU-" prefix that nvidia-smi and DCGM show.
        if uuid != "unknown" and not uuid.startswith(("GPU-", "MIG-")):
            uuid = f"GPU-{uuid}"
    return {
        "rank": dist.get_rank() if _distributed() else 0,
        "local_rank": int(os.environ.get("LOCAL_RANK", -1)),
        "host": socket.gethostname(),
        "gpu_uuid": uuid,
    }


# ---- local timers ---------------------------------------------------------

@dataclass
class Timings:
    """CPU stopwatch: cumulative seconds per phase, plus the change since last log.

    The training loop adds to the fields itself, for example
    ``timings.data_loading += elapsed``. Nothing is timed automatically, and
    time that is never added to a field is missing from the ratios.

    Limitation: GPU work is asynchronous, so a phase that launches GPU work can
    look too short, and whichever later phase waits for the GPU looks too long.
    Use CudaSpanTimer for true GPU time.
    """

    starting: float = 0.0          # setup before the first step
    data_loading: float = 0.0      # waiting for the next batch
    forward_backward: float = 0.0  # forward and backward passes
    grad_clip: float = 0.0         # gradient clipping
    optimize: float = 0.0          # optimizer step
    logging: float = 0.0           # collecting and writing metrics
    checkpointing: float = 0.0     # saving checkpoints
    eval: float = 0.0              # evaluation runs

    def __post_init__(self):
        # Totals at the previous get_stats() call. Not a dataclass field, so it
        # is left out of asdict() and therefore out of checkpoints.
        self._last = asdict(self)

    def to_dict(self) -> Dict[str, float]:
        """Totals to save in a checkpoint."""
        return asdict(self)

    def load_state_dict(self, state_dict):
        """Restore totals from a checkpoint.

        Missing or unknown phases only produce a warning, so checkpoints still
        load after a phase is added or removed. state_dict is not modified.
        """
        known = asdict(self)
        missing = [k for k in known if k not in state_dict]
        unknown = [k for k in state_dict if k not in known]
        for key in known:
            if key in state_dict:
                setattr(self, key, state_dict[key])
        self._last = asdict(self)  # restored time is not part of this window
        if missing:
            logger.warning(f"Missing keys when reloading Timings: {missing}")
        if unknown:
            logger.warning(f"Unknown keys when reloading Timings: {unknown}")
        logger.info(f"Reloaded timings: {asdict(self)}")

    def get_stats(self) -> Dict[str, float]:
        """Return cum/, ratio/, window/ and window_ratio/ for every phase.

        Call once per log step: each call starts a new window, so a second call
        straight after the first returns zeros for window/.
        """
        cum = asdict(self)
        window = {k: v - self._last[k] for k, v in cum.items()}
        self._last = cum
        cum_total, win_total = sum(cum.values()), sum(window.values())
        stats = {}
        for k in cum:
            stats[f"cum/{k}"] = float(cum[k])
            # The "> 0" checks avoid dividing by zero before any time is recorded.
            stats[f"ratio/{k}"] = cum[k] / cum_total if cum_total > 0 else 0.0
            stats[f"window/{k}"] = float(window[k])
            stats[f"window_ratio/{k}"] = window[k] / win_total if win_total > 0 else 0.0
        return stats


class CudaSpanTimer:
    """Elapsed GPU-timeline time per named span, from CUDA events.

    How it works: a CUDA event is a marker placed in the GPU's work queue. The
    GPU timestamps it on reaching it. One marker before a section and one after
    give the section's time on the GPU, without making the CPU wait.

    This is elapsed time, not busy time. It includes idle gaps inside the span,
    such as waiting for the CPU to launch kernels or for a collective. Under DDP
    and FSDP, gradient sync runs inside backward(), so "backward" includes
    waiting for slower ranks.

    Without CUDA, span() does nothing and the means are NaN.
    """

    def __init__(self, names: Sequence[str]):
        self.enabled = torch.cuda.is_available()
        self.names = list(names)
        # Per name: (start, end) event pairs not yet read, oldest first.
        self._pending: Dict[str, deque] = {n: deque() for n in self.names}

    @contextmanager
    def span(self, name: str):
        """Time the enclosed code: ``with spans.span("forward"): ...``"""
        # Fail loudly on a typo; otherwise its data would silently go missing.
        if name not in self._pending:
            raise ValueError(f"Unknown span {name!r}; declared spans: {self.names}")
        if not self.enabled:
            yield
            return
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()  # queues a marker; does not wait
        try:
            yield
        finally:
            end.record()
            self._pending[name].append((start, end))

    def collect(self) -> Dict[str, float]:
        """Total and mean seconds for spans that have finished.

        Never blocks. A span still running is counted in the next window, so
        windows can hold different numbers of spans. Compare ranks on the mean,
        not the total.
        """
        out = {}
        for name, pending in self._pending.items():
            total_ms, n = 0.0, 0
            # query() is True once the GPU has passed the marker. Spans finish in
            # order, so stop at the first unfinished one.
            while pending and pending[0][1].query():
                start, end = pending.popleft()
                total_ms += start.elapsed_time(end)  # milliseconds
                n += 1
            out[f"gpu_time/{name}"] = total_ms / 1000.0
            out[f"gpu_time_mean/{name}"] = total_ms / 1000.0 / n if n else NAN
        return out


class StepTimeTracker:
    """Rolling step times on this rank.

    Shows jitter over time. It cannot find a slow rank, because synchronous
    training makes every rank wait for the slowest, so all ranks show about the
    same step time. Use RankReporter for that.
    """

    def __init__(self, window: int = 100, skip_first: int = 5):
        """
        window:      how many recent steps to keep.
        skip_first:  how many initial steps to ignore as warm-up.
        """
        self._times: deque = deque(maxlen=window)  # drops the oldest when full
        self._skip = skip_first  # compilation, allocator growth, cold caches

    def update(self, step_seconds: float):
        """Record one step's duration."""
        if self._skip > 0:
            self._skip -= 1
            return
        self._times.append(step_seconds)

    def get_stats(self) -> Dict[str, float]:
        """Return the step/ metrics. All NaN until a step has been recorded."""
        keys = ("mean_s", "p50_s", "p95_s", "max_s", "cv", "max_over_mean")
        if not self._times:
            return {f"step/{k}": NAN for k in keys}
        xs = sorted(self._times)
        n = len(xs)
        mean = sum(xs) / n
        std = math.sqrt(sum((x - mean) ** 2 for x in xs) / n)
        values = (  # same order as keys
            mean,
            statistics.median(xs),
            xs[math.ceil(0.95 * n) - 1],  # nearest rank; equals max below n=20
            xs[-1],
            std / mean if mean > 0 else 0.0,
            xs[-1] / mean if mean > 0 else 0.0,
        )
        return {f"step/{k}": v for k, v in zip(keys, values)}


def torch_memory_stats(reset_peak: bool = False) -> Dict[str, float]:
    """PyTorch allocator state, which DCGM cannot see.

    PyTorch takes large blocks of GPU memory and hands out pieces itself. DCGM
    sees only the blocks; this shows how they are used inside. See the glossary
    at the top for each key. Returns {} without CUDA.

    reset_peak: if True, peaks cover the time since the previous call. If False,
        they cover the whole process, unless something else resets them.
    """
    if not torch.cuda.is_available():
        return {}
    s = torch.cuda.memory_stats()

    def gb(key: str) -> float:
        return s.get(key, 0) / GIB

    out = {
        # Peaks since process start, or since the last call with reset_peak.
        "active_gb": gb("active_bytes.all.peak"),
        "allocated_gb": gb("allocated_bytes.all.peak"),
        "reserved_gb": gb("reserved_bytes.all.peak"),
        # Cached but unallocated. Large values are normal between steps.
        "cached_free_gb": gb("reserved_bytes.all.current") - gb("allocated_bytes.all.current"),
        # The closer signal for fragmentation.
        "inactive_split_gb": gb("inactive_split_bytes.all.current"),
        # Running counts, not per window: look for increases.
        "num_alloc_retries": float(s.get("num_alloc_retries", 0)),
        "num_ooms": float(s.get("num_ooms", 0)),
    }
    if reset_peak:
        torch.cuda.reset_peak_memory_stats()
    return out


def estimate_mfu(tokens_per_sec: float, flops_per_token: float, peak_tflops: float) -> float:
    """Model FLOPs utilization for ONE GPU: useful FLOPs / peak FLOPs, 0 to 1.

    tokens_per_sec:   per GPU. Divide global throughput by world size.
    flops_per_token:  training cost, forward plus backward. For MoE models, count
                      only the experts each token actually uses.
    peak_tflops:      the datasheet dense peak for the dtype in use.
    """
    if peak_tflops <= 0:
        return 0.0
    return tokens_per_sec * flops_per_token / (peak_tflops * 1e12)


# ---- fallback hardware readings -------------------------------------------

# NVML's bits for why the GPU is running below its requested clock.
THROTTLE_BITS = {
    "sw_power_cap": 0x04,
    "hw_slowdown": 0x08,
    "sw_thermal": 0x20,
    "hw_thermal": 0x40,
    "hw_power_brake": 0x80,
}
GPU_GAUGES = ("gpu_util_pct", "sm_clock_mhz", "mem_clock_mhz", "power_w", "temp_c",
              "pcie_tx_mb_s", "pcie_rx_mb_s")
HOST_GAUGES = ("host_cpu_pct", "host_iowait_pct", "host_ram_avail_gb")
# Counters that only go up. Reported as the increase during the window.
COUNTERS = ("ecc_uncorrected", "ecc_corrected", "nvlink_errors", "ib_errors", "ib_xmit_wait")
IB_ERROR_FILES = ("symbol_error", "link_error_recovery", "link_downed", "port_rcv_errors",
                  "local_link_integrity_errors")

# Good defaults for RankReporter(context=...): shown on each STRAGGLER line.
HW_CONTEXT = ("hw/sm_clock_mhz_mean", "hw/temp_c_max", "hw/power_w_mean",
              "hw/throttle_bad_frac", "hw/xid_new", "hw/host_cpu_pct_mean")


class HardwareSampler:
    """Background thread reading this rank's GPU and host. Fallback for DCGM.

    Three rules keep it from harming training:
      1. The training loop never waits for the hardware. get_stats() only copies
         numbers the thread has already collected, so a stuck driver cannot
         block a step.
      2. A failed reading becomes NaN. It never raises into training.
      3. It makes no collectives, so it cannot cause a hang.

    With log_dir set, every sample is also written straight away as one JSON line
    to hw_rank<N>.jsonl. That file is what you read after a crash. It has no
    rotation or size limit.

    Host and network values describe the whole machine, so ranks on the same
    host report the same numbers. Do not add them up.
    """

    SLOW_EVERY = 10  # NVLink needs many calls, so read it every 10th sample
    MAX_LINKS = 18

    def __init__(self, interval_s: float = 1.0, log_dir: Optional[str] = None,
                 ib_root: str = "/sys/class/infiniband"):
        self.interval_s = interval_s
        self.identity = rank_identity()
        self._ib_root = Path(ib_root)
        self._lock = threading.Lock()  # guards the fields shared with get_stats()
        self._stop = threading.Event()
        self._handle = None
        self._xid_set = None
        self._readers: Dict[str, Callable[[], float]] = {}
        self._cpu_prev: Optional[List[int]] = None
        self._file = None

        # Shared with get_stats():
        self._gauges: Dict[str, List[float]] = {}  # this window's readings
        self._throttle: List[int] = []             # this window's raw bitmasks
        self._latest: Dict[str, float] = {}        # newest counter values
        self._base: Dict[str, float] = {}          # counters at window start
        self._net_latest: Optional[Tuple[float, float, float]] = None  # time, tx, rx bytes
        self._net_base: Optional[Tuple[float, float, float]] = None
        self._links = NAN
        self._xid_new, self._xid_last = 0, -1
        self._samples = 0
        self._last_sample = time.monotonic()

        # Setup problems disable a feature instead of stopping training.
        try:
            self._open_gpu()
        except Exception as e:
            self._handle = None
            logger.warning(f"HardwareSampler: no GPU readings ({type(e).__name__}: {e})")
        if log_dir is not None:
            try:
                Path(log_dir).mkdir(parents=True, exist_ok=True)
                path = Path(log_dir) / f"hw_rank{self.identity['rank']}.jsonl"
                self._file = open(path, "a", buffering=1)  # flush after every line
                self._file.write(json.dumps({"identity": self.identity}) + "\n")
            except OSError as e:
                self._file = None
                logger.warning(f"HardwareSampler: not writing a log file ({e})")

        # daemon=True: a stuck thread cannot keep a finished job alive.
        self._thread = threading.Thread(target=self._loop, name="hw-sampler", daemon=True)
        self._thread.start()

    # -- setup --

    def _open_gpu(self):
        if pynvml is None:
            raise RuntimeError("pynvml is missing; pip install nvidia-ml-py")
        uuid = str(self.identity["gpu_uuid"])
        if not uuid.startswith("GPU-"):
            # Never guess by index: it could be another rank's GPU.
            raise RuntimeError(f"cannot identify this rank's GPU (uuid={uuid})")
        pynvml.nvmlInit()
        h = self._handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)

        def ecc(kind):
            return lambda: pynvml.nvmlDeviceGetTotalEccErrors(h, kind, pynvml.NVML_VOLATILE_ECC)

        def pcie(direction):  # KB/s -> MB/s; blocks this thread for about 20 ms
            return lambda: pynvml.nvmlDeviceGetPcieThroughput(h, direction) / 1024

        # Newer drivers renamed "throttle reasons" to "event reasons".
        throttle = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None) or \
            pynvml.nvmlDeviceGetCurrentClocksThrottleReasons
        readers = {
            "gpu_util_pct": lambda: pynvml.nvmlDeviceGetUtilizationRates(h).gpu,
            "sm_clock_mhz": lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
            "mem_clock_mhz": lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM),
            "power_w": lambda: pynvml.nvmlDeviceGetPowerUsage(h) / 1000,  # mW -> W
            "temp_c": lambda: pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
            "pcie_tx_mb_s": pcie(pynvml.NVML_PCIE_UTIL_TX_BYTES),
            "pcie_rx_mb_s": pcie(pynvml.NVML_PCIE_UTIL_RX_BYTES),
            "throttle": lambda: throttle(h),
            "ecc_uncorrected": ecc(pynvml.NVML_MEMORY_ERROR_TYPE_UNCORRECTED),
            "ecc_corrected": ecc(pynvml.NVML_MEMORY_ERROR_TYPE_CORRECTED),
        }
        # Try each once and drop what this GPU does not support. Other errors may
        # be temporary, so those readers are kept and tried again.
        unsupported = (pynvml.NVMLError_NotSupported, pynvml.NVMLError_FunctionNotFound)
        for name, fn in readers.items():
            try:
                fn()
            except unsupported:
                continue
            except pynvml.NVMLError:
                pass
            self._readers[name] = fn

        try:  # XIDs arrive as events, so subscribe to them
            xid_set = pynvml.nvmlEventSetCreate()
            pynvml.nvmlDeviceRegisterEvents(h, pynvml.nvmlEventTypeXidCriticalError, xid_set)
            self._xid_set = xid_set
        except pynvml.NVMLError as e:
            logger.warning(f"HardwareSampler: XID errors will not be reported ({e})")

    # -- readings; all run on the background thread --

    def _read_nvlink(self) -> Tuple[Optional[int], Optional[int]]:
        """(links up, total link errors). None where not supported."""
        up, errors = None, None
        kinds = [getattr(pynvml, n) for n in (
            "NVML_NVLINK_ERROR_DL_REPLAY", "NVML_NVLINK_ERROR_DL_RECOVERY",
            "NVML_NVLINK_ERROR_DL_CRC_FLIT", "NVML_NVLINK_ERROR_DL_CRC_DATA",
        ) if hasattr(pynvml, n)]
        for link in range(self.MAX_LINKS):
            try:
                active = pynvml.nvmlDeviceGetNvLinkState(self._handle, link) == pynvml.NVML_FEATURE_ENABLED
            except pynvml.NVMLError:
                continue  # this GPU has no such link
            up = (up or 0) + int(active)
            for kind in kinds:
                try:
                    errors = (errors or 0) + pynvml.nvmlDeviceGetNvLinkErrorCounter(self._handle, link, kind)
                except pynvml.NVMLError:
                    pass  # some GPU generations do not offer these counters
        return up, errors

    def _read_xids(self) -> List[int]:
        codes = []
        while self._xid_set is not None and len(codes) < 32:
            try:
                codes.append(int(pynvml.nvmlEventSetWait(self._xid_set, 0).eventData))
            except pynvml.NVMLError:  # a timeout here just means nothing is pending
                break
        return codes

    def _read_host(self) -> Dict[str, float]:
        """CPU and memory from /proc. Linux only."""
        out = {}
        with open("/proc/stat") as f:
            # user nice system idle iowait irq softirq steal, in clock ticks
            now = [int(x) for x in f.readline().split()[1:9]]
        if self._cpu_prev is not None:
            d = [a - b for a, b in zip(now, self._cpu_prev)]
            total = sum(d)
            if total > 0:
                out["host_cpu_pct"] = 100.0 * (total - d[3] - d[4]) / total
                out["host_iowait_pct"] = 100.0 * d[4] / total
        self._cpu_prev = now
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    out["host_ram_avail_gb"] = int(line.split()[1]) * 1024 / GIB
                    break
        return out

    def _read_ib(self) -> Optional[Dict[str, int]]:
        """Totals over every InfiniBand/RoCE port on this host, or None."""
        def read(path: Path) -> int:
            try:
                return int(path.read_text())
            except (OSError, ValueError):
                return 0  # not every adapter has every counter

        ports = list(self._ib_root.glob("*/ports/*/counters"))
        if not ports:
            return None
        return {
            # The kernel counts data in 4-byte units.
            "tx": 4 * sum(read(p / "port_xmit_data") for p in ports),
            "rx": 4 * sum(read(p / "port_rcv_data") for p in ports),
            "ib_errors": sum(read(p / f) for p in ports for f in IB_ERROR_FILES),
            "ib_xmit_wait": sum(read(p / "port_xmit_wait") for p in ports),
        }

    def _sample(self, n: int):
        """Read everything once, then publish it under the lock."""
        # The slow part. The lock is NOT held, so training never waits for it.
        values: Dict[str, float] = {}
        for name, fn in self._readers.items():
            try:
                values[name] = fn()
            except pynvml.NVMLError:
                pass  # missing for this sample only
        links = None
        if self._handle is not None and n % self.SLOW_EVERY == 0:
            links, link_errors = self._read_nvlink()
            if link_errors is not None:
                values["nvlink_errors"] = link_errors
        xids = self._read_xids()
        try:
            values.update(self._read_host())
        except (OSError, ValueError, IndexError):
            pass
        ib = self._read_ib()
        now = time.monotonic()
        if ib is not None:
            values["ib_errors"], values["ib_xmit_wait"] = ib["ib_errors"], ib["ib_xmit_wait"]

        # The quick part: memory updates only.
        with self._lock:
            before = self._latest.get("ecc_uncorrected")
            for name in GPU_GAUGES + HOST_GAUGES:
                if name in values:
                    self._gauges.setdefault(name, []).append(float(values[name]))
            if "throttle" in values:
                self._throttle.append(int(values["throttle"]))
            for name in COUNTERS:
                if name in values:
                    self._latest[name] = values[name]
                    self._base.setdefault(name, values[name])
            if ib is not None:
                self._net_latest = (now, ib["tx"], ib["rx"])
                self._net_base = self._net_base or self._net_latest
            if links is not None:
                self._links = float(links)
            if xids:
                self._xid_new += len(xids)
                self._xid_last = xids[-1]
            self._samples += 1
            self._last_sample = now

        # Report serious faults now: training may not reach its next log step.
        where = f"host={self.identity['host']} rank={self.identity['rank']} gpu={self.identity['gpu_uuid']}"
        for code in xids:
            logger.error(f"GPU XID {code} {where}")
        if values.get("ecc_uncorrected", 0) > (before or 0):
            logger.error(f"GPU uncorrected ECC errors: {values['ecc_uncorrected']} {where}")

        if self._file is not None:
            record = {"utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **values}
            if links is not None:
                record["nvlink_active_links"] = links
            if ib is not None:
                record["ib_tx_bytes"], record["ib_rx_bytes"] = ib["tx"], ib["rx"]
            if xids:
                record["xids"] = xids
            try:
                self._file.write(json.dumps(record) + "\n")
            except (OSError, ValueError) as e:  # disk full, or closed by close()
                self._file = None
                if not self._stop.is_set():
                    logger.warning(f"HardwareSampler: stopped writing the log file ({e})")

    def _loop(self):
        n, warned = 0, False
        while not self._stop.is_set():
            try:
                self._sample(n)
            except Exception:  # last resort: monitoring must not die or spread
                if not warned:
                    logger.exception("HardwareSampler: sample failed; will keep trying")
                    warned = True
            n += 1
            self._stop.wait(self.interval_s)  # sleeps, but wakes at once on close()

    # -- called by the training loop --

    def get_stats(self) -> Dict[str, float]:
        """Return the hw/ metrics and start a new window. Never blocks on hardware.

        Call once per log step. The set of keys is always the same. If the window
        is shorter than interval_s it may hold no samples, which gives NaN.
        """
        with self._lock:
            gauges, self._gauges = self._gauges, {}
            throttle, self._throttle = self._throttle, []
            base, self._base = self._base, dict(self._latest)
            latest = dict(self._latest)
            net0, net1 = self._net_base, self._net_latest
            self._net_base = self._net_latest
            links = self._links
            xid_new, self._xid_new = self._xid_new, 0
            xid_last = self._xid_last
            samples, self._samples = self._samples, 0
            age = time.monotonic() - self._last_sample

        out: Dict[str, float] = {}
        for name in GPU_GAUGES + HOST_GAUGES:
            xs = gauges.get(name)
            out[f"hw/{name}_min"] = min(xs) if xs else NAN
            out[f"hw/{name}_mean"] = sum(xs) / len(xs) if xs else NAN
            out[f"hw/{name}_max"] = max(xs) if xs else NAN

        def share(mask: int) -> float:
            return sum(bool(b & mask) for b in throttle) / len(throttle) if throttle else NAN

        for name, bit in THROTTLE_BITS.items():
            out[f"hw/throttle_{name}_frac"] = share(bit)
        out["hw/throttle_bad_frac"] = share(
            sum(bit for name, bit in THROTTLE_BITS.items() if name != "sw_power_cap"))

        for name in COUNTERS:
            # max(0, ...) covers a counter that was reset, e.g. by a driver reload.
            out[f"hw/{name}_new"] = float(max(0, latest[name] - base[name])) if name in latest else NAN
        moved = net0 is not None and net1 is not None and net1[0] > net0[0]
        for i, name in ((1, "tx"), (2, "rx")):
            out[f"hw/ib_{name}_gb_s"] = max(0, net1[i] - net0[i]) / (net1[0] - net0[0]) / 1e9 if moved else NAN
        out["hw/nvlink_active_links"] = links
        out["hw/xid_new"] = float(xid_new) if self._xid_set is not None else NAN
        out["hw/xid_last"] = float(xid_last)
        out["hw/samples"] = float(samples)
        out["hw/sample_age_s"] = age
        return out

    def close(self):
        """Stop the thread. Waits at most 2 s, in case the driver is stuck."""
        self._stop.set()
        self._thread.join(timeout=2.0)
        f, self._file = self._file, None
        if f is not None and not self._thread.is_alive():
            f.close()


# ---- cross-rank straggler detection ---------------------------------------

class StragglerProbe:
    """Two measurements that do not depend on DDP, FSDP or model code.

    ``sync_wait_s``: how long this rank waited for the others at a sync point.
        The last rank to arrive waits least, so a LOW value is the bad one.
        RankReporter turns this into ``lateness_s``, where high is bad. Run after
        data loading and before forward, it shows ranks delayed by input loading
        or the CPU since the last sync.
    ``probe_s``: a fixed local matmul with no communication. Every rank does
        identical work, so a rank that is consistently slow here has a slow GPU
        (clocks, power, thermals). It does not exercise memory bandwidth or the
        network, so a normal value does not rule those out.

    run() is a collective and drains the GPU, so call it every N steps on every
    rank, not every step.
    """

    def __init__(self, size: int = 4096, iters: int = 10, repeats: int = 3):
        """
        size:     the matrices are size x size. Two stay in GPU memory, about
                  64 MiB in total at the default.
        iters:    matmuls per measurement.
        repeats:  measurements per run; the fastest one is kept.
        """
        cuda = torch.cuda.is_available()
        self.device = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
        self.iters, self.repeats = iters, repeats
        dtype = torch.bfloat16 if cuda else torch.float32
        # Constant fill leaves the training RNG state untouched.
        self._a = torch.full((size, size), 1.0 / size, dtype=dtype, device=self.device)
        self._out = torch.empty_like(self._a)  # reused, so no allocation is timed
        self._matmul_s()  # warm up

    @torch.no_grad()
    def _matmul_s(self) -> float:
        """Seconds for ``iters`` matmuls, best of ``repeats``.

        Interruptions can only add time, so the minimum is the cleanest estimate
        of the GPU's real speed.
        """
        best = math.inf
        for _ in range(self.repeats):
            _drain()  # start with an idle GPU
            t0 = time.perf_counter()
            for _ in range(self.iters):
                torch.mm(self._a, self._a, out=self._out)
            _drain()  # the matmuls were only queued; wait for them to finish
            best = min(best, time.perf_counter() - t0)
        return best

    def run(self) -> Dict[str, float]:
        """COLLECTIVE. Take both measurements on this rank."""
        # Finish earlier GPU work first, so a rank with a backlog arrives late
        # instead of having the backlog counted as waiting.
        _drain()
        wait = 0.0  # with a single process there is nobody to wait for
        if _distributed():
            token = torch.zeros(1, device=_collective_device())
            t0 = time.perf_counter()
            # The value does not matter. all_reduce cannot finish until every
            # rank has joined, so its duration is the time spent waiting.
            dist.all_reduce(token)
            _drain()
            wait = time.perf_counter() - t0
        return {"sync_wait_s": wait, "probe_s": self._matmul_s()}


class RankReporter:
    """Gathers a fixed set of per-rank timings and names the slow ranks.

    ``keys`` maps each metric to the smallest gap over the median (seconds)
    worth reporting. Higher must mean worse.

    A rank is flagged when BOTH are true:
      1. value > median * (1 + rel_tol), so it is slow in relative terms.
      2. value - median > the key's gap, so tiny differences are ignored.
    Example: with rel_tol 0.10, a gap of 0.05 and a median of 0.100 s, a rank is
    flagged only above 0.150 s.

    The median is the reference because a few stragglers barely move it. If half
    the ranks or more are slow, the median is slow too and little or nothing is
    flagged. Compare ``ranks/<key>_median`` with a healthy run to catch that.

    ``lateness_s`` is special: it is computed from the ``sync_wait_s`` that
    StragglerProbe returns.

    The gathered tensor always has one slot per key. A missing value becomes
    NaN, so a failed measurement cannot mismatch the collective and hang the job.

    ``context`` names extra values, such as HW_CONTEXT, that are gathered but not
    compared. They are printed on the STRAGGLER line of the flagged rank, so you
    see that rank's clocks and temperature next to the slowdown.
    """

    def __init__(self, keys: Dict[str, float], rel_tol: float = 0.10, context: Sequence[str] = ()):
        """COLLECTIVE: create it on every rank, with the same keys and context."""
        self.keys = sorted(keys)  # same slot order on every rank
        self.context = list(context)  # gathered after the keys, in this order
        self.min_gap = dict(keys)
        self.rel_tol = rel_tol
        self._warned: set = set()  # undeclared keys already warned about
        self._window_start = datetime.now(timezone.utc)
        # Exchange labels once here, so report() only has to send numbers.
        me = ((self.keys, self.context), rank_identity())
        if _distributed():
            everyone: List[Optional[Tuple]] = [None] * dist.get_world_size()
            dist.all_gather_object(everyone, me)
        else:
            everyone = [me]
        # Every rank sees the same list, so all of them fail here together.
        if any(k != everyone[0][0] for k, _ in everyone):
            raise ValueError(f"RankReporter keys or context differ across ranks: {[k for k, _ in everyone]}")
        self.identities = [identity for _, identity in everyone]  # index = rank
        self.is_main = me[1]["rank"] == 0

    def _gather(self, local: Dict[str, float], context: Dict[str, float]) -> List[List[float]]:
        """COLLECTIVE. Return rows[rank] = key values, then context values."""
        row = []
        for key in self.keys:
            # lateness_s travels as raw sync_wait_s; report() converts it, because
            # that needs the values from all ranks.
            value = local.get("sync_wait_s" if key == "lateness_s" else key)
            row.append(NAN if value is None else float(value))
        row += [float(context.get(name, NAN)) for name in self.context]
        if not _distributed():
            return [row]
        t = torch.tensor(row, dtype=torch.float64, device=_collective_device())
        rows = [torch.empty_like(t) for _ in range(dist.get_world_size())]
        dist.all_gather(rows, t)
        return torch.stack(rows).cpu().tolist()

    def report(self, local: Dict[str, float], step: Optional[int] = None,
               context: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """COLLECTIVE. Returns the same metrics on every rank; rank 0 logs.

        local:  this rank's values. A key may be left out if it does not apply or
                could not be measured; it is then excluded from the comparison.
        step:   only used in the log line.
        context: where to find the declared context values. Pass everything from
                HardwareSampler.get_stats(); names not declared are ignored.
        """
        # Warn once per undeclared key, then ignore it. Not worth stopping a run.
        extra = set(local) - set(self.keys) - {"sync_wait_s"} - self._warned
        if extra:
            self._warned |= extra
            logger.warning(f"RankReporter ignores undeclared keys: {sorted(extra)}")

        rows = self._gather(local, context or {})
        # UTC time range since the last report: the range to open in Prometheus.
        start, now = self._window_start, datetime.now(timezone.utc)
        self._window_start = now

        out: Dict[str, float] = {}
        for i, key in enumerate(self.keys):
            # rank -> value, leaving out ranks that sent NaN.
            values = {r: row[i] for r, row in enumerate(rows) if math.isfinite(row[i])}
            if key == "lateness_s" and values:
                # Whoever waited longest arrived first. Everyone else's lateness
                # is how much less they waited. Example: waits of 0.20, 0.20 and
                # 0.01 s become lateness of 0, 0 and 0.19 s.
                longest = max(values.values())
                values = {r: longest - v for r, v in values.items()}
            out[f"ranks/{key}_reporting"] = float(len(values))
            if not values:
                # Emit the same metric names anyway, so dashboards do not break.
                out.update({f"ranks/{key}_{s}": NAN for s in ("min", "median", "max")})
                out[f"ranks/{key}_max_rank"] = -1.0
                out[f"ranks/{key}_slow_ranks"] = 0.0
                continue
            # median_low returns a real rank's value, not an average of two. With
            # 2 ranks it picks the faster one, so the slower can still be flagged.
            median = statistics.median_low(values.values())
            worst = max(values, key=values.get)
            slow = sorted(  # flagged ranks, slowest first
                (r for r, v in values.items()
                 if v > median * (1 + self.rel_tol) and v - median > self.min_gap[key]),
                key=values.get, reverse=True,
            )
            out[f"ranks/{key}_min"] = min(values.values())
            out[f"ranks/{key}_median"] = median
            out[f"ranks/{key}_max"] = values[worst]
            out[f"ranks/{key}_max_rank"] = float(worst)
            out[f"ranks/{key}_slow_ranks"] = float(len(slow))
            if self.is_main:
                # One flagged report can be noise. The same rank flagged again
                # and again is a real problem.
                for r in slow[:5]:  # cap the log if many ranks are slow
                    who = self.identities[r]
                    extras = "".join(
                        f" {name}={v:.4g}" for name, v in zip(self.context, rows[r][len(self.keys):]))
                    logger.warning(
                        f"STRAGGLER step={step} metric={key} rank={r} host={who['host']} "
                        f"local_rank={who['local_rank']} gpu={who['gpu_uuid']} "
                        f"value={values[r]:.4f}s median={median:.4f}s "
                        f"window={start:%Y-%m-%dT%H:%M:%SZ}/{now:%Y-%m-%dT%H:%M:%SZ}{extras}"
                    )
                if len(slow) > 5:
                    logger.warning(f"STRAGGLER step={step} metric={key}: {len(slow) - 5} more slow ranks")
        return out
