"""Runtime selection for CUDA devices supported by the installed PyTorch build."""

import logging
import re
from typing import Literal, Sequence, Tuple

import torch


DeviceType = Literal["cpu", "cuda"]
logger = logging.getLogger(__name__)


def _architecture_matches(
    capability: Tuple[int, int], architectures: Sequence[str]
) -> bool:
    """Return whether a compiled CUDA binary can execute on this GPU."""
    major, minor = capability
    for architecture in architectures:
        match = re.fullmatch(r"(?:sm|compute)_(\d+)", architecture)
        if match is None:
            continue

        compiled_capability = int(match.group(1))
        compiled_major, compiled_minor = divmod(compiled_capability, 10)
        if compiled_major == major and compiled_minor <= minor:
            return True
        if architecture.startswith("compute_") and (
            compiled_major < major
            or (compiled_major == major and compiled_minor <= minor)
        ):
            return True
    return False


def _cuda_compatibility() -> Tuple[bool, str]:
    """Check that CUDA is usable and PyTorch includes code for the active GPU."""
    if not torch.cuda.is_available():
        return False, "PyTorch reports that CUDA is unavailable"

    try:
        capability = torch.cuda.get_device_capability()
        name = torch.cuda.get_device_name()
        architectures = torch.cuda.get_arch_list()
    except (RuntimeError, AssertionError) as error:
        return False, f"Could not inspect the CUDA device: {error}"

    if not _architecture_matches(capability, architectures):
        arch = f"sm_{capability[0]}{capability[1]}"
        return (
            False,
            f"{name} ({arch}) is not supported by this PyTorch build "
            f"(compiled architectures: {', '.join(architectures) or 'none'})",
        )
    return True, f"using {name} (sm_{capability[0]}{capability[1]})"


def select_device(requested: Literal["auto", "cpu", "cuda"] = "auto") -> DeviceType:
    """Select a supported CUDA device or fall back to CPU."""
    if requested == "cpu":
        return "cpu"

    compatible, details = _cuda_compatibility()
    if requested == "cuda":
        if not compatible:
            raise RuntimeError(f"CUDA was requested but is unavailable: {details}")
        logger.info("CUDA device selected: %s", details)
        return "cuda"

    if compatible:
        logger.info("CUDA device selected automatically: %s", details)
        return "cuda"

    logger.warning("Falling back to CPU: %s", details)
    return "cpu"
