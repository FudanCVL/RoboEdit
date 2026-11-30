"""Qwen-Image-2.1 (diffusers QwenImage21Pipeline), at most 10 input images."""
import torch

from .common import canvas, seed_everything


class QwenImage21:
    name = "qwen-image-2.1"
    max_input_images = 10

    def __init__(self):
        from diffusers import QwenImage21Pipeline
        self.pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1", torch_dtype=torch.bfloat16)
        self.pipe.enable_model_cpu_offload()

    @torch.inference_mode()
    def edit(self, prompt, images, current, seed):
        seed_everything(seed)
        width, height = canvas(images[current].size, 32)
        generator = torch.Generator(device="cuda").manual_seed(seed)
        # output_resolution sets the area every input image is resized to before encoding (pipeline default 1024).
        # With six or more references the per-layer KV cache does not fit in 80 GB; attention is recomputed instead.
        return self.pipe(prompt=prompt, image=images, width=width, height=height, generator=generator,
                         num_inference_steps=40, true_cfg_scale=1.0, output_resolution=2048,
                         use_kv_cache=len(images) < 6).images[0]
