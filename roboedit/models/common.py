"""Shared steps of the diffusers backends."""
import math
import random

import numpy as np
import torch


def seed_everything(seed):
    """Seed Python, NumPy and torch; return the CPU generator the pipelines sample with."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return torch.Generator(device="cpu").manual_seed(seed)


def canvas(size, grid):
    """The grid canvas closest to the input size, never upscaled, aspect ratio as close as possible."""
    width, height = size
    widths = {max(grid, int(f(width / grid)) * grid) for f in (math.floor, math.ceil)}
    heights = {max(grid, int(f(height / grid)) * grid) for f in (math.floor, math.ceil)}
    return min(((w, h) for w in widths for h in heights),
               key=lambda wh: (math.log(wh[0] / width) ** 2 + math.log(wh[1] / height) ** 2,
                               abs(math.log((wh[0] / wh[1]) / (width / height)))))
