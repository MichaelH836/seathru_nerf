from math import pi
from typing import Dict, Literal, Optional, Tuple

import torch
from torch import Tensor, nn

from nerfstudio.cameras.rays import RaySamples
from nerfstudio.fields.base_field import Field, get_normalized_directions
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.field_components.mlp import MLP
from nerfstudio.field_components.activations import trunc_exp
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.field_components.encodings import HashEncoding, SHEncoding
from nerfstudio.field_components.spatial_distortions import SpatialDistortion

from seathru.seathru_fieldheadnames import SeathruHeadNames


class NeRFEncoding(nn.Module):
    """Native PyTorch sinusoidal encoding for 3D positions."""

    def __init__(self, num_frequencies: int = 6) -> None:
        super().__init__()
        self.register_buffer(
            "frequencies", 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        )

    def get_out_dim(self) -> int:
        """Return the encoded feature dimension for 3D inputs."""
        return int(self.frequencies.numel()) * 3 * 2

    def forward(self, inputs: Tensor) -> Tensor:
        phases = inputs.unsqueeze(-2) * self.frequencies.to(inputs)[:, None] * pi
        encoded = torch.cat((torch.sin(phases), torch.cos(phases)), dim=-1)
        return encoded.flatten(start_dim=-2)


class SeathruField(Field):
    """Field for Seathru-NeRF. Default configuration is the big model.

    Args:
        aabb: parameters of scene aabb bounds
        num_levels: number of levels of the hashmap for the object base MLP
        min_res: minimum resolution of the hashmap for the object base MLP
        max_res: maximum resolution of the hashmap for the object base MLP
        log2_hashmap_size: size of the hashmap for the object base MLP
        features_per_level: number of features per level of the hashmap for the object
                            base MLP
        num_layers: number of hidden layers for the object base MLP
        hidden_dim: dimension of hidden layers for the object base MLP
        bottleneck_dim: bottleneck dimension between object base MLP and object head MLP
        num_layers_colour: number of hidden layers for colour MLP
        hidden_dim_colour: dimension of hidden layers for colour MLP
        num_layers_medium: number of hidden layers for medium MLP
        hidden_dim_medium: dimension of hidden layers for medium MLP
        spatial_distortion: spatial distortion to apply to the scene
        implementation: PyTorch implementation of the encodings and MLPs
        use_viewing_dir_obj_rgb: whether to use viewing direction in object rgb MLP
        object_density_bias: bias for object density
        medium_density_bias: bias for medium density
    """

    aabb: Tensor

    def __init__(
        self,
        aabb: Tensor,
        num_levels: int = 16,
        min_res: int = 16,
        max_res: int = 8192,
        log2_hashmap_size: int = 21,
        features_per_level: int = 2,
        num_layers: int = 2,
        hidden_dim: int = 256,
        bottleneck_dim: int = 63,
        num_layers_colour: int = 3,
        hidden_dim_colour: int = 256,
        num_layers_medium: int = 2,
        hidden_dim_medium: int = 128,
        spatial_distortion: Optional[SpatialDistortion] = None,
        implementation: Literal["torch"] = "torch",
        position_encoding_type: Literal["hash", "nerf"] = "hash",
        nerf_encoding_levels: int = 6,
        use_viewing_dir_obj_rgb: bool = False,
        object_density_bias: float = 0.0,
        medium_density_bias: float = 0.0,
    ) -> None:
        super().__init__()

        # Register buffers
        self.register_buffer("aabb", aabb)
        self.register_buffer("max_res", torch.tensor(max_res))
        self.register_buffer("num_levels", torch.tensor(num_levels))
        self.register_buffer("log2_hashmap_size", torch.tensor(log2_hashmap_size))

        self.bottleneck_dim = bottleneck_dim
        self.spatial_distortion = spatial_distortion
        self.use_viewing_dir_obj_rgb = use_viewing_dir_obj_rgb
        self.object_density_bias = object_density_bias
        self.medium_density_bias = medium_density_bias
        self.direction_encoding = SHEncoding(levels=4, implementation=implementation)
        self.colour_activation = nn.Sigmoid()
        self.sigma_activation = nn.Softplus()

        if position_encoding_type == "hash":
            hash_encoding = HashEncoding(
                num_levels=num_levels,
                min_res=min_res,
                max_res=max_res,
                log2_hashmap_size=log2_hashmap_size,
                features_per_level=features_per_level,
                implementation=implementation,
            )
            self.hash_map: Optional[HashEncoding] = hash_encoding
            self.position_encoding: nn.Module = hash_encoding
            position_encoding_dim = hash_encoding.get_out_dim()
        elif position_encoding_type == "nerf":
            self.hash_map = None
            nerf_encoding = NeRFEncoding(nerf_encoding_levels)
            self.position_encoding = nerf_encoding
            position_encoding_dim = nerf_encoding.get_out_dim()
        else:
            raise ValueError(f"Unknown position encoding: {position_encoding_type}")

        # ------------------------Object network------------------------
        # Slim mlp for object
        self.object_mlp_base_mlp = MLP(
            in_dim=position_encoding_dim,
            num_layers=num_layers,
            layer_width=hidden_dim,
            out_dim=1 + self.bottleneck_dim,
            activation=nn.ReLU(),
            out_activation=None,
            implementation=implementation,
        )

        # Object mlp_base
        self.object_mlp_base = torch.nn.Sequential(
            self.position_encoding, self.object_mlp_base_mlp
        )

        # Object colour MLP
        direction_enc_out_dim = 0
        if self.use_viewing_dir_obj_rgb:
            direction_enc_out_dim = self.direction_encoding.get_out_dim()

        self.mlp_colour = MLP(
            in_dim=direction_enc_out_dim + self.bottleneck_dim,
            num_layers=num_layers_colour,
            layer_width=hidden_dim_colour,
            out_dim=3,
            activation=nn.ReLU(),
            out_activation=nn.Sigmoid(),
            implementation=implementation,
        )

        # ------------------------Medium network------------------------
        # Medium MLP
        self.medium_mlp = MLP(
            in_dim=self.direction_encoding.get_out_dim(),
            num_layers=num_layers_medium,
            layer_width=hidden_dim_medium,
            out_dim=9,
            activation=nn.Softplus(),
            out_activation=None,
            implementation=implementation,
        )

    def get_density(self, ray_samples: RaySamples) -> Tuple[Tensor, Tensor]:
        """Compute output of object base MLP. (This function builds on the nerfacto
           implementation)

        Args:
            ray_samples: RaySamples object containing the ray samples.

        Returns:
            Tuple containing the object density and the bottleneck vector.
        """
        if self.spatial_distortion is not None:
            positions = ray_samples.frustums.get_positions()
            positions = self.spatial_distortion(positions)
            # Normalize positions from [-2, 2] to [0, 1]
            positions = (positions + 2.0) / 4.0
        else:
            # If working with scene box instead of scene contraction
            positions = SceneBox.get_normalized_positions(
                ray_samples.frustums.get_positions(), self.aabb
            )

        # Make sure the tcnn gets inputs between 0 and 1
        selector = ((positions > 0.0) & (positions < 1.0)).all(dim=-1)
        positions = positions * selector[..., None]
        self._sample_locations = positions

        # Make sure to turn gradients on for the sample locations
        if not self._sample_locations.requires_grad:
            self._sample_locations.requires_grad = True

        # Forward pass through the object base MLP
        positions_flat = positions.view(-1, 3)
        h_object = self.object_mlp_base(positions_flat).view(
            *ray_samples.frustums.shape, -1
        )
        density_before_activation, bottleneck_vector = torch.split(
            h_object, [1, self.bottleneck_dim], dim=-1
        )

        # From nerfacto: "Rectifying the density with an exponential is much more stable
        # than a ReLU or softplus, because it enables high post-activation (float32)
        # density outputs from smaller internal (float16) parameters."
        density_before_activation = density_before_activation + self.object_density_bias
        density = trunc_exp(density_before_activation.to(positions))
        density = density * selector[..., None]
        return density, bottleneck_vector

    def get_outputs(  # type: ignore
        self, ray_samples: RaySamples, density_embedding: Optional[Tensor] = None
    ) -> Dict[SeathruHeadNames, Tensor]:
        """Compute outputs of object and medium networks (except object density).

        Args:
            ray_samples: RaySamples object containing the ray samples.
            density_embedding: Bottleneck vector (output of object base MLP).

        Returns:
            Dictionary containing the outputs seathru network.
        """
        assert density_embedding is not None
        outputs = {}

        # Encode directions
        directions = get_normalized_directions(ray_samples.frustums.directions)
        outputs_shape = ray_samples.frustums.directions.shape[:-1]

        if self.use_viewing_dir_obj_rgb:
            directions_flat = directions.view(-1, 3)
            directions_encoded = self.direction_encoding(directions_flat)
            h_object = torch.cat(
                [directions_encoded, density_embedding.view(-1, self.bottleneck_dim)],
                dim=-1,
            )
        else:
            h_object = density_embedding.view(-1, self.bottleneck_dim)

        # Object colour MLP forward pass
        rgb_object = self.mlp_colour(h_object).view(*outputs_shape, -1).to(directions)
        outputs[FieldHeadNames.RGB] = rgb_object

        # Medium MLP forward pass
        # Directions are constant across samples on each ray, so evaluate the
        # medium network once per ray and broadcast its outputs over samples.
        directions_per_ray = directions[..., 0, :]
        if self.use_viewing_dir_obj_rgb:
            directions_encoded_per_ray = directions_encoded.view(
                *outputs_shape, -1
            )[..., 0, :]
        else:
            directions_encoded_per_ray = self.direction_encoding(directions_per_ray)
        medium_base_out = self.medium_mlp(directions_encoded_per_ray)
        medium_base_out = medium_base_out.unsqueeze(-2).expand(
            *outputs_shape, medium_base_out.shape[-1]
        )

        # different activations for different outputs
        medium_rgb = (
            self.colour_activation(medium_base_out[..., :3])
            .view(*outputs_shape, -1)
            .to(directions)
        )
        medium_bs = (
            self.sigma_activation(medium_base_out[..., 3:6] + self.medium_density_bias)
            .view(*outputs_shape, -1)
            .to(directions)
        )
        medium_attn = (
            self.sigma_activation(medium_base_out[..., 6:] + self.medium_density_bias)
            .view(*outputs_shape, -1)
            .to(directions)
        )

        outputs[SeathruHeadNames.MEDIUM_RGB] = medium_rgb
        outputs[SeathruHeadNames.MEDIUM_BS] = medium_bs
        outputs[SeathruHeadNames.MEDIUM_ATTN] = medium_attn

        return outputs
