import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path


def _run_command(
    args: list[str],
    cwd: Path | None = None,
) -> str | None:
    try:
        result = subprocess.run(
            args,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )

        return result.stdout.strip()

    except (OSError, subprocess.SubprocessError):
        return None


def _get_cpu_model() -> str | None:
    system = platform.system()

    if system == "Darwin":
        model = _run_command([
            "sysctl", "-n", "machdep.cpu.brand_string"
        ])

        if model:
            return model

    elif system == "Linux":
        try:
            with open("/proc/cpuinfo") as file:
                for line in file:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass

    return platform.processor() or None


def _get_total_ram_bytes() -> int | None:
    if platform.system() == "Darwin":
        value = _run_command([
            "sysctl", "-n", "hw.memsize"
        ])

        if value and value.isdigit():
            return int(value)

    try:
        return (
            os.sysconf("SC_PHYS_PAGES")
            * os.sysconf("SC_PAGE_SIZE")
        )
    except (AttributeError, OSError, ValueError):
        return None


def _get_git_info(
    project_root: Path,
) -> dict[str, str | bool | None]:

    commit = _run_command(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
    )

    status = _run_command(
        ["git", "status", "--porcelain"],
        cwd=project_root,
    )

    return {
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
    }


def collect_environment(
    project_root: Path,
    *,
    include_git: bool = True,
) -> dict[str, object]:

    thread_variables = [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]

    return {
        "timestamp_utc": datetime.now(
            UTC
        ).isoformat(),

        "system": {
            "os": platform.system(),
            "os_release": platform.release(),
            "os_version": platform.version(),
            "architecture": platform.machine(),
        },

        "hardware": {
            "cpu_model": _get_cpu_model(),
            "logical_cpu_count": os.cpu_count(),
            "total_ram_bytes": _get_total_ram_bytes(),
        },

        "software": {
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "python_executable": sys.executable,
            "numpy": version("numpy"),
            "pandas": version("pandas"),
        },

        "threading": {
            name: os.environ.get(name)
            for name in thread_variables
        },

        "git": _get_git_info(project_root) if include_git else None,
    }
