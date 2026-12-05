"""Describe the Python environment it runs in: interpreter, torch and its GPU view, every package.

Run by tools/windows-test-all.ps1 with each engine venv's python.exe; the output lands in
packages-<venv>.txt of the test result. Standard library only, and it never raises: a broken
torch is exactly what the report has to show.
"""

from __future__ import annotations

import importlib.metadata
import platform
import sys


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
    sys.stdout.write(report())
