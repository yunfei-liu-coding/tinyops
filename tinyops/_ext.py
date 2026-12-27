"""Build and load the tinyops PyTorch extension module."""
from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_PACKAGE_DIR = Path(__file__).resolve().parent
_REPO_DIR = _PACKAGE_DIR.parent
_CSRC_DIR = _REPO_DIR / "csrc"
_BUILD_DIR = _REPO_DIR / "build"
# Optional CUTLASS checkout used by the GEMM-based operators (e.g. ``linear``).
_CUTLASS_INCLUDE_DIR = _REPO_DIR / "3rdparty" / "cutlass" / "include"

# Architectures the extension targets by default: A100 (sm_80), RTX 30xx /
# A10 (sm_86) and RTX 50xx / Blackwell (sm_120). Archs not supported by the
# local torch/nvcc (e.g. sm_120 on CUDA 11.8) are dropped automatically.
_DEFAULT_CUDA_ARCH_LIST = ("8.0", "8.6", "12.0")


def _source_files() -> list[str]:
    """Return the C++/CUDA sources that make up the extension module."""
    op_sources = sorted((_CSRC_DIR / "ops").glob("*.cu"))
    return [str(_CSRC_DIR / "tinyops.cpp"), *(str(path) for path in op_sources)]


def _normalize_arch(name: str) -> str:
    """Normalize ``sm_80`` / ``compute_80`` / ``80`` to the dotted ``8.0`` form."""
    for prefix in ("sm_", "compute_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    if "." in name:
        return name
    return f"{int(name[:-1])}.{int(name[-1])}"


def _nvcc_supported_archs() -> set[str] | None:
    """Return compute capabilities supported by the local nvcc, or ``None``."""
    candidates: list[Path] = []
    for var in ("CUDA_HOME", "CUDA_PATH"):
        home = os.environ.get(var)
        if home:
            candidates.append(Path(home) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc"))
    which = shutil.which("nvcc")
    if which:
        candidates.append(Path(which))
    for nvcc in candidates:
        if not nvcc.exists():
            continue
        try:
            result = subprocess.run(
                [str(nvcc), "--list-gpu-arch"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode != 0:
            continue
        archs = {
            _normalize_arch(line.strip())
            for line in result.stdout.splitlines()
            if line.strip().startswith("compute_")
        }
        if archs:
            return archs
    return None


def _default_cuda_arch_list() -> str | None:
    """Return the default ``TORCH_CUDA_ARCH_LIST``, filtered by local support.

    Returns ``None`` when the user already set ``TORCH_CUDA_ARCH_LIST``, when
    building without CUDA, or when none of the default archs can be built
    (in which case torch falls back to auto-detection from visible GPUs).
    """
    if os.environ.get("TORCH_CUDA_ARCH_LIST") or not torch.version.cuda:
        return None
    torch_archs = {_normalize_arch(name) for name in torch.cuda.get_arch_list()}
    nvcc_archs = _nvcc_supported_archs()
    selected = [
        arch
        for arch in _DEFAULT_CUDA_ARCH_LIST
        if (not torch_archs or arch in torch_archs)
        and (nvcc_archs is None or arch in nvcc_archs)
    ]
    if not selected:
        return None
    # Emit PTX for the newest arch so the binary stays forward-compatible.
    selected[-1] += "+PTX"
    return ";".join(selected)


def _find_compatible_vsdevcmd() -> str | None:
    """Locate ``VsDevCmd.bat`` of the newest CUDA-supported Visual Studio (<= 2022)."""
    if sys.platform != "win32":
        return None
    vswhere = (
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe"
    )
    if not vswhere.exists():
        return None
    try:
        result = subprocess.run(
            [str(vswhere), "-all", "-prerelease", "-products", "*", "-format", "json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        installs = json.loads(result.stdout)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
        return None
    candidates: list[tuple[int, str]] = []
    for install in installs:
        try:
            major = int(str(install.get("installationVersion", "0")).split(".")[0])
        except ValueError:
            continue
        # CUDA 13 rejects MSVC newer than VS 2022 (17.x).
        if major > 17:
            continue
        vsdevcmd = Path(install.get("installationPath", "")) / "Common7" / "Tools" / "VsDevCmd.bat"
        if vsdevcmd.exists():
            candidates.append((major, str(vsdevcmd)))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _capture_msvc_env(vsdevcmd: str) -> dict[str, str]:
    """Run ``VsDevCmd.bat`` and capture the resulting environment variables."""
    result = subprocess.run(
        f'call "{vsdevcmd}" -arch=x64 >nul && set', shell=True, capture_output=True
    )
    env: dict[str, str] = {}
    for line in result.stdout.decode("mbcs", errors="replace").splitlines():
        key, sep, value = line.partition("=")
        if sep and key:
            env[key] = value
    return env


@functools.lru_cache(maxsize=None)
def load_extension() -> None:
    """Compile (when stale) and load the tinyops extension library.

    The library is built into ``<repo>/build`` with ninja via
    ``torch.utils.cpp_extension.load`` and registers its operators under the
    ``torch.ops.tinyops`` namespace. CUDA targets default to sm_80 / sm_86 /
    sm_120 (filtered by what the local torch/nvcc supports); set
    ``TORCH_CUDA_ARCH_LIST`` to override.
    """
    old_env = dict(os.environ)
    try:
        if os.name == "nt":
            # torch runs ninja in the newest VS dev prompt, which may be newer
            # than CUDA supports (e.g. VS 2026 with CUDA 13). Point the build at
            # a compatible VS installation instead.
            vsdevcmd = _find_compatible_vsdevcmd()
            if vsdevcmd is not None:
                os.environ.update(_capture_msvc_env(vsdevcmd))
            # torch decodes `cl` output with the OEM code page on Windows; with a
            # UTF-8 console this raises UnicodeDecodeError during the ABI check.
            os.environ["TORCH_DONT_CHECK_COMPILER_ABI"] = "1"

        arch_list = _default_cuda_arch_list()
        if arch_list is not None:
            os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list

        _BUILD_DIR.mkdir(parents=True, exist_ok=True)
        include_paths = [str(_CSRC_DIR / "include")]
        if _CUTLASS_INCLUDE_DIR.is_dir():
            include_paths.append(str(_CUTLASS_INCLUDE_DIR))
        load(
            name="tinyops_C",
            sources=_source_files(),
            extra_include_paths=include_paths,
            extra_cflags=["/O2"] if os.name == "nt" else ["-O2"],
            extra_cuda_cflags=["-O3"],
            build_directory=str(_BUILD_DIR),
            is_python_module=False,
            verbose=False,
        )
    finally:
        os.environ.clear()
        os.environ.update(old_env)


@functools.lru_cache(maxsize=None)
def get_namespace():
    """Load the extension on first use and return the ``torch.ops.tinyops`` namespace."""
    load_extension()
    return torch.ops.tinyops
