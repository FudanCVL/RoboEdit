"""Qwen-Image-Edit-2511 through diffusers QwenImageEditPlusPipeline (one GPU)."""
import math
import random

import numpy as np
import torch

CHECKPOINT = "Qwen/Qwen-Image-Edit-2511"
PARAMETERS = dict(num_inference_steps=40, true_cfg_scale=4.0, guidance_scale=1.0, negative_prompt=" ")


def canvas(size, grid=16):
    """The grid canvas closest to the input size (log-distance per side), never upscaled."""
    width, height = size
    widths = {max(grid, int(f(width / grid)) * grid) for f in (math.floor, math.ceil)}
    heights = {max(grid, int(f(height / grid)) * grid) for f in (math.floor, math.ceil)}
    return min(((w, h) for w in widths for h in heights),
               key=lambda wh: (math.log(wh[0] / width) ** 2 + math.log(wh[1] / height) ** 2,
                               abs(math.log((wh[0] / wh[1]) / (width / height)))))


class QwenImageEdit:
    name = "qwen-image-edit"
    max_input_images = None

    def __init__(self):
        from diffusers import QwenImageEditPlusPipeline
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(CHECKPOINT, torch_dtype=torch.bfloat16).to("cuda")

    @torch.inference_mode()
    def edit(self, prompt, images, current, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        width, height = canvas(images[current].size)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return self.pipe(prompt=prompt, image=images, width=width, height=height, generator=generator,
                         **PARAMETERS).images[0]
