"""Qwen-Image-Edit-2511 (diffusers QwenImageEditPlusPipeline)."""
import torch

from .common import canvas, seed_everything


class QwenImageEdit:
    name = "qwen-image-edit"
    max_input_images = None

    def __init__(self):
        from diffusers import QwenImageEditPlusPipeline
        self.pipe = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511",
                                                              torch_dtype=torch.bfloat16).to("cuda")

    @torch.inference_mode()
    def edit(self, prompt, images, current, seed):
        width, height = canvas(images[current].size, 16)
        return self.pipe(prompt=prompt, image=images, width=width, height=height, generator=seed_everything(seed),
                         num_inference_steps=40, true_cfg_scale=4.0, guidance_scale=1.0, negative_prompt=" ").images[0]
