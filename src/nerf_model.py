"""
Part 2.4: Neural Radiance Field MLP
Network structure based on the homework diagram

Position branch:
    (x, y, z) -> positional encoding with L=10 -> 63-dimensional vector
    -> 4 layers of Linear(256) + ReLU
    -> concatenate with the original encoded position input (skip connection)
    -> 4 more layers of Linear(256) + ReLU
    -> density output: Linear(1) + ReLU
    -> feature output: Linear(256)

Color branch:
    (r_d) -> positional encoding with L=4 -> 27-dimensional vector
    -> concatenate feature vector with encoded direction
    -> Linear(256) + ReLU -> Linear(128) + ReLU -> Linear(3) + Sigmoid
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """
    Applies positional encoding of the form:
    PE(x) = {x, sin(2^0*pi*x), cos(2^0*pi*x), ..., sin(2^(L-1)*pi*x), cos(2^(L-1)*pi*x)}

    If the input has dimension d, the encoded output has dimension d * (1 + 2L).
    """

    def __init__(self, input_dim: int, L: int = 10):
        super().__init__()
        self.input_dim = input_dim
        self.L = L
        self.output_dim = input_dim * (1 + 2 * L)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = [x]
        for l in range(self.L):
            freq = 2.0**l * math.pi
            encoded.append(torch.sin(freq * x))
            encoded.append(torch.cos(freq * x))
        return torch.cat(encoded, dim=-1)


class NeRF(nn.Module):
    def __init__(
        self,
        pos_L: int = 10,
        dir_L: int = 4,
        hidden_dim: int = 256,
        skip_layer: int = 4,
    ):
        super().__init__()

        self.pos_pe = PositionalEncoding(input_dim=3, L=pos_L)
        self.dir_pe = PositionalEncoding(input_dim=3, L=dir_L)

        pos_dim = self.pos_pe.output_dim  # encoded position dimension = 63
        dir_dim = self.dir_pe.output_dim  # encoded position dimension = 27

        # Position branch: first 4 layers before applying the skip connection
        layers_before = []
        in_dim = pos_dim
        for _ in range(skip_layer):
            layers_before.append(nn.Linear(in_dim, hidden_dim))
            layers_before.append(nn.ReLU())
            in_dim = hidden_dim
        self.layers_before_skip = nn.Sequential(*layers_before)

        # Position branch: next 4 layers after concatenating the skip input
        # input dimension -> hidden_dim + pos_dim
        layers_after = []
        in_dim = hidden_dim + pos_dim
        for _ in range(skip_layer):
            layers_after.append(nn.Linear(in_dim, hidden_dim))
            layers_after.append(nn.ReLU())
            in_dim = hidden_dim
        self.layers_after_skip = nn.Sequential(*layers_after)

        # Density prediction head
        self.density_head = nn.Sequential(nn.Linear(hidden_dim, 1), nn.ReLU())

        # Feature vector passed to the color branch
        self.feature_linear = nn.Linear(hidden_dim, hidden_dim)

        # Color prediction head
        self.color_head = nn.Sequential(
            nn.Linear(hidden_dim + dir_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 3),
            nn.Sigmoid(),
        )

    def forward(self, positions: torch.Tensor, directions: torch.Tensor):
        """
        Args:
            positions: sampled 3D points along rays, shaped (num_pixels, num_samples, 3)
            directions: ray directions, shaped (num_pixels, 3)

        Returns:
            rgbs: predicted RGB values for each sampled point, shaped (num_pixels, num_samples, 3)
            sigmas: predicted densities for each sampled point, shaped (num_pixels, num_samples, 1)
        """

        num_pixels, num_samples, _ = positions.shape
        pos_flat = positions.reshape(-1, 3)
        dir_flat = directions.unsqueeze(1).expand(-1, num_samples, -1).reshape(-1, 3)

        pos_enc = self.pos_pe(pos_flat)
        dir_enc = self.dir_pe(dir_flat)

        h = self.layers_before_skip(pos_enc)
        h = torch.cat(
            [h, pos_enc], dim=-1
        )  # concatenate encoded position through the skip connection
        h = self.layers_after_skip(h)

        sigma = self.density_head(h)
        feature = self.feature_linear(h)
        rgb = self.color_head(torch.cat([feature, dir_enc], dim=-1))

        return rgb.reshape(num_pixels, num_samples, 3), sigma.reshape(
            num_pixels, num_samples, 1
        )
