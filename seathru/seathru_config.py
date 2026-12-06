from copy import deepcopy
from typing import Literal

from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.plugins.types import MethodSpecification
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig
from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManagerConfig
from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.configs.base_config import ViewerConfig

from seathru.seathru_model import SeathruModelConfig


# Base method configuration
seathru_method = MethodSpecification(
    config=TrainerConfig(
        method_name="seathru-nerf",
        steps_per_eval_batch=500,
        steps_per_save=2000,
        max_num_iterations=100000,
        mixed_precision=True,
        pipeline=VanillaPipelineConfig(
            datamanager=VanillaDataManagerConfig(
                dataparser=NerfstudioDataParserConfig(),
                train_num_rays_per_batch=16384,
                eval_num_rays_per_batch=4096,
            ),
            model=SeathruModelConfig(eval_num_rays_per_chunk=1 << 15),
        ),
        optimizers={
            "proposal_networks": {
                "optimizer": AdamOptimizerConfig(lr=2e-3, eps=1e-8),
                "scheduler": ExponentialDecaySchedulerConfig(
                    lr_final=1e-5, max_steps=500000, warmup_steps=1024
                ),
            },
            "fields": {
                "optimizer": AdamOptimizerConfig(lr=2e-3, eps=1e-8, max_norm=0.001),
                "scheduler": ExponentialDecaySchedulerConfig(
                    lr_final=1e-5, max_steps=500000, warmup_steps=1024
                ),
            },
            "camera_opt": {
                "mode": "off",
                "optimizer": AdamOptimizerConfig(lr=6e-4, eps=1e-8, weight_decay=1e-2),
                "scheduler": ExponentialDecaySchedulerConfig(
                    lr_final=6e-6, max_steps=500000
                ),
            },
        },
        viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
        vis="viewer",
    ),
    description="SeaThru-NeRF for underwater scenes.",
)

# Lite method configuration
seathru_method_lite = MethodSpecification(
    config=TrainerConfig(
        method_name="seathru-nerf-lite",
        steps_per_eval_batch=500,
        steps_per_save=2000,
        max_num_iterations=50000,
        mixed_precision=False,
        pipeline=VanillaPipelineConfig(
            datamanager=VanillaDataManagerConfig(
                dataparser=NerfstudioDataParserConfig(),
                train_num_rays_per_batch=8192,
                eval_num_rays_per_batch=4096,
            ),
            model=SeathruModelConfig(
                eval_num_rays_per_chunk=1 << 15,
                num_nerf_samples_per_ray=64,
                num_proposal_samples_per_ray=(256, 128),
                max_res=2048,
                log2_hashmap_size=19,
                implementation="torch",
                hidden_dim=64,
                bottleneck_dim=31,
                hidden_dim_colour=64,
                hidden_dim_medium=64,
                proposal_net_args_list=[
                    {
                        "hidden_dim": 16,
                        "log2_hashmap_size": 17,
                        "num_levels": 5,
                        "max_res": 128,
                        "use_linear": False,
                    },
                    {
                        "hidden_dim": 16,
                        "log2_hashmap_size": 17,
                        "num_levels": 5,
                        "max_res": 256,
                        "use_linear": False,
                    },
                ],
            ),
        ),
        optimizers={
            "proposal_networks": {
                "optimizer": AdamOptimizerConfig(lr=2e-3, eps=1e-8),
                "scheduler": ExponentialDecaySchedulerConfig(
                    lr_final=1e-5, max_steps=500000, warmup_steps=1024
                ),
            },
            "fields": {
                "optimizer": AdamOptimizerConfig(lr=2e-3, eps=1e-8, max_norm=0.001),
                "scheduler": ExponentialDecaySchedulerConfig(
                    lr_final=1e-5, max_steps=500000, warmup_steps=1024
                ),
            },
            "camera_opt": {
                "mode": "off",
                "optimizer": AdamOptimizerConfig(lr=6e-4, eps=1e-8, weight_decay=1e-2),
                "scheduler": ExponentialDecaySchedulerConfig(
                    lr_final=6e-6, max_steps=500000
                ),
            },
        },
        viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
        vis="viewer",
    ),
    description="Light SeaThru-NeRF for underwater scenes.",
)


def _low_memory_lite_method(
    method_name: str, device_type: Literal["cpu", "cuda"], train_rays: int
) -> TrainerConfig:
    """Create a small-batch, pure-PyTorch variant of the lite method."""
    config = deepcopy(seathru_method_lite.config)
    config.method_name = method_name
    config.machine.device_type = device_type
    config.mixed_precision = False

    datamanager = config.pipeline.datamanager
    datamanager.train_num_rays_per_batch = train_rays
    datamanager.eval_num_rays_per_batch = min(train_rays, 64)

    model = config.pipeline.model
    model.implementation = "torch"
    model.eval_num_rays_per_chunk = 256
    model.num_levels = 12
    model.log2_hashmap_size = 17
    model.hidden_dim = 32
    model.bottleneck_dim = 15
    model.hidden_dim_colour = 32
    model.hidden_dim_medium = 32
    model.num_proposal_samples_per_ray = (64, 32)
    model.num_nerf_samples_per_ray = 32
    model.proposal_net_args_list = [
        {
            "hidden_dim": 8,
            "log2_hashmap_size": 14,
            "num_levels": 4,
            "max_res": 128,
            "use_linear": False,
        },
        {
            "hidden_dim": 8,
            "log2_hashmap_size": 14,
            "num_levels": 4,
            "max_res": 256,
            "use_linear": False,
        },
    ]
    config.viewer.num_rays_per_chunk = 256
    return config


seathru_method_lite_cpu = MethodSpecification(
    config=_low_memory_lite_method(
        method_name="seathru-nerf-lite-cpu",
        device_type="cpu",
        train_rays=64,
    ),
    description="Low-memory, CPU-compatible SeaThru-NeRF Lite.",
)

seathru_method_lite_legacy_cuda = MethodSpecification(
    config=_low_memory_lite_method(
        method_name="seathru-nerf-lite-legacy-cuda",
        device_type="cuda",
        train_rays=128,
    ),
    description="Low-memory PyTorch SeaThru-NeRF Lite for legacy CUDA GPUs.",
)


def _cpu_method_config() -> TrainerConfig:
    """Create the standalone, CPU-only SeaThru-NeRF profile."""
    config = deepcopy(seathru_method_lite.config)
    config.method_name = "seathru-nerf-cpu"
    config.machine.device_type = "cpu"
    config.mixed_precision = False

    datamanager = config.pipeline.datamanager
    datamanager.camera_res_scale_factor = 0.5
    datamanager.train_num_rays_per_batch = 128
    datamanager.eval_num_rays_per_batch = 256
    datamanager.images_on_gpu = False
    if hasattr(datamanager, "cache_images_type"):
        setattr(datamanager, "cache_images_type", "uint8")

    model = config.pipeline.model
    model.implementation = "torch"
    model.position_encoding_type = "hash"
    model.nerf_encoding_levels = 6
    model.eval_num_rays_per_chunk = 256
    model.num_levels = 12
    model.max_res = 1024
    model.log2_hashmap_size = 16
    model.hidden_dim = 32
    model.bottleneck_dim = 16
    model.hidden_dim_colour = 32
    model.hidden_dim_medium = 32
    model.num_nerf_samples_per_ray = 24
    model.num_proposal_samples_per_ray = (64, 32)
    model.num_proposal_iterations = 2
    model.proposal_net_args_list = [
        {
            "hidden_dim": 8,
            "log2_hashmap_size": 14,
            "num_levels": 4,
            "max_res": 128,
            "use_linear": False,
        },
        {
            "hidden_dim": 8,
            "log2_hashmap_size": 14,
            "num_levels": 4,
            "max_res": 256,
            "use_linear": False,
        },
    ]
    config.viewer.num_rays_per_chunk = 256
    return config


seathru_method_cpu = MethodSpecification(
    config=_cpu_method_config(),
    description="CPU-optimised SeaThru-NeRF with reduced memory requirements.",
)
