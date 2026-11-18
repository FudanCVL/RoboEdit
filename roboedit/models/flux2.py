"""FLUX.2-dev (diffusers Flux2Pipeline); spread over all visible GPUs, or CPU offload on one."""
import torch

from .common import canvas, seed_everything


class Flux2:
    name = "flux-2-dev"
    max_input_images = None

    def __init__(self):
        from diffusers import Flux2Pipeline
        gpus = torch.cuda.device_count()
        if gpus > 1:
            self.pipe = Flux2Pipeline.from_pretrained("black-forest-labs/FLUX.2-dev", torch_dtype=torch.bfloat16,
                                                      device_map="balanced")
        else:
            self.pipe = Flux2Pipeline.from_pretrained("black-forest-labs/FLUX.2-dev", torch_dtype=torch.bfloat16)
            self.pipe.enable_model_cpu_offload()

    @torch.inference_mode()
    def edit(self, prompt, images, current, seed):
        width, height = canvas(images[current].size, 16)
        return self.pipe(prompt=prompt, image=images, width=width, height=height, generator=seed_everything(seed),
                         num_inference_steps=50, guidance_scale=4.0).images[0]
