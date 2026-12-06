from unittest.mock import patch

import pytest

from seathru.hardware import _architecture_matches, select_device
from seathru.seathru_config import (
    seathru_method_lite_cpu,
    seathru_method_lite_legacy_cuda,
)


@pytest.mark.parametrize(
    ("capability", "architectures", "expected"),
    [
        ((5, 2), ["sm_50"], True),
        ((5, 2), ["compute_50"], True),
        ((5, 2), ["sm_75"], False),
        ((7, 5), ["sm_70"], True),
    ],
)
def test_architecture_matches(capability, architectures, expected):
    assert _architecture_matches(capability, architectures) is expected


def test_auto_selection_falls_back_when_cuda_is_unavailable():
    with patch("seathru.hardware.torch.cuda.is_available", return_value=False):
        assert select_device() == "cpu"


def test_auto_selection_uses_a_compatible_legacy_gpu():
    with patch(
        "seathru.hardware.torch.cuda.is_available", return_value=True
    ), patch(
        "seathru.hardware.torch.cuda.get_device_capability",
        return_value=(5, 2),
    ), patch(
        "seathru.hardware.torch.cuda.get_device_name",
        return_value="GeForce GTX 970M",
    ), patch(
        "seathru.hardware.torch.cuda.get_arch_list",
        return_value=["sm_50", "sm_60"],
    ):
        assert select_device() == "cuda"


def test_auto_selection_rejects_a_gpu_missing_from_the_build():
    with patch(
        "seathru.hardware.torch.cuda.is_available", return_value=True
    ), patch(
        "seathru.hardware.torch.cuda.get_device_capability",
        return_value=(5, 2),
    ), patch(
        "seathru.hardware.torch.cuda.get_device_name",
        return_value="GeForce GTX 970M",
    ), patch(
        "seathru.hardware.torch.cuda.get_arch_list",
        return_value=["sm_75", "sm_86"],
    ):
        assert select_device() == "cpu"


def test_explicit_cuda_request_fails_when_cuda_is_incompatible():
    with patch("seathru.hardware.torch.cuda.is_available", return_value=False):
        with pytest.raises(RuntimeError, match="CUDA was requested"):
            select_device("cuda")


def test_low_memory_profiles_are_small_and_pytorch_only():
    cpu = seathru_method_lite_cpu.config
    cuda = seathru_method_lite_legacy_cuda.config

    assert cpu.machine.device_type == "cpu"
    assert cuda.machine.device_type == "cuda"
    for config in (cpu, cuda):
        assert config.mixed_precision is False
        assert config.pipeline.model.implementation == "torch"
        assert config.pipeline.model.num_nerf_samples_per_ray == 32
        assert config.pipeline.datamanager.train_num_rays_per_batch <= 128
