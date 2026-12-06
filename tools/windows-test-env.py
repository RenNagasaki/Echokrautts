"""Describe the Python environment it runs in: interpreter, torch and its GPU view, every package.

Run by tools/windows-test-all.ps1 with each engine venv's python.exe; the output lands in
packages-<venv>.txt of the test result. Standard library only, and it never raises: a broken
torch is exactly what the report has to show.

``--bench`` prints a small speed probe instead (bench-<venv>.txt): torch's build config, CPU
matmul/conv throughput with the thread count Pocket uses, and GPU convolutions at changing
lengths with MIOpen on and off. The first call of a new length is reported apart from the
steady state, because that is where a per-shape MIOpen search shows up.
"""

from __future__ import annotations

import importlib.metadata
import platform
import sys
import time


def torch_report() -> list[str]:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - any import failure is the finding
        return [f"torch: import failed: {type(exc).__name__}: {exc}"]
    lines = [
        f"torch: {torch.__version__}",
        f"torch.version.hip: {getattr(torch.version, 'hip', None)}",
        f"torch.version.cuda: {torch.version.cuda}",
        f"torch.distributed available: {torch.distributed.is_available()}",
    ]
    try:
        available = torch.cuda.is_available()
        lines.append(f"torch.cuda.is_available: {available}")
        for i in range(torch.cuda.device_count() if available else 0):
            props = torch.cuda.get_device_properties(i)
            # Only a ROCm build has a meaningful gfx arch; CUDA builds repeat the device name here.
            arch = getattr(props, "gcnArchName", "") if torch.version.hip else ""
            lines.append(f"device {i}: {props.name} {props.total_memory / 2**30:.1f} GB {arch}".rstrip())
    except Exception as exc:  # noqa: BLE001
        lines.append(f"torch.cuda query failed: {type(exc).__name__}: {exc}")
    return lines


CPU_THREADS = 4
"""What Pocket uses by default (pocket_backend.cpu_threads)."""
CONV_LENGTHS = (1000, 1500, 2200, 1500)
"""The repeated length shows whether a shape seen once stays fast."""


def _timed(fn, sync=lambda: None) -> float:
    sync()
    start = time.perf_counter()
    fn()
    sync()
    return time.perf_counter() - start


def cpu_bench(torch) -> list[str]:
    torch.set_num_threads(CPU_THREADS)
    a = torch.randn(1024, 1024)
    b = torch.randn(1024, 1024)
    torch.mm(a, b)
    reps = 10
    seconds = _timed(lambda: [torch.mm(a, b) for _ in range(reps)])
    gflops = 2 * 1024**3 * reps / seconds / 1e9
    x = torch.randn(1, 512, 4000)
    w = torch.randn(512, 512, 7)
    torch.nn.functional.conv1d(x, w, padding=3)
    conv_ms = _timed(lambda: torch.nn.functional.conv1d(x, w, padding=3)) * 1000
    return [
        f"cpu threads: {torch.get_num_threads()} (set {CPU_THREADS})",
        f"cpu matmul 1024 fp32: {gflops:.1f} GFLOP/s",
        f"cpu conv1d 512x512 k7 len 4000: {conv_ms:.1f} ms",
    ]


def gpu_conv_bench(torch, mode: str) -> list[str]:
    cudnn = torch.backends.cudnn
    cudnn.enabled = mode != "native"
    cudnn.benchmark = mode == "miopen-benchmark"
    sync = torch.cuda.synchronize
    w = torch.randn(512, 512, 7, device="cuda")
    wt = torch.randn(512, 256, 16, device="cuda")
    lines = []
    for length in CONV_LENGTHS:
        x = torch.randn(1, 512, length, device="cuda")

        def run():
            torch.nn.functional.conv1d(x, w, padding=3)
            torch.nn.functional.conv_transpose1d(x, wt, stride=8, padding=4)

        first = _timed(run, sync)
        steady = min(_timed(run, sync) for _ in range(5))
        lines.append(f"gpu conv {mode} len {length}: first {first * 1000:.1f} ms, steady {steady * 1000:.2f} ms")
    return lines


def bench_report() -> str:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return f"torch: import failed: {type(exc).__name__}: {exc}\n"
    lines = [f"torch: {torch.__version__}"]
    for title, probe in (
        ("config", lambda: torch.__config__.show().splitlines()),
        ("parallel", lambda: torch.__config__.parallel_info().splitlines()),
        ("cpu", lambda: cpu_bench(torch)),
        ("gpu miopen", lambda: gpu_conv_bench(torch, "miopen") if torch.cuda.is_available() else ["no gpu"]),
        ("gpu native", lambda: gpu_conv_bench(torch, "native") if torch.cuda.is_available() else ["no gpu"]),
    ):
        try:
            lines += probe()
        except Exception as exc:  # noqa: BLE001 - one failed probe must not hide the others
            lines.append(f"{title} failed: {type(exc).__name__}: {exc}")
    return "\n".join(lines) + "\n"


def package_lines() -> list[str]:
    seen = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            seen[name.lower()] = f"{name}=={dist.version}"
    return [seen[key] for key in sorted(seen)]


def report() -> str:
    lines = [f"python: {sys.version.split()[0]} ({sys.executable})", f"platform: {platform.platform()}"]
    lines += torch_report()
    lines += ["", "packages:"] + package_lines()
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.stdout.write(bench_report() if "--bench" in sys.argv[1:] else report())
