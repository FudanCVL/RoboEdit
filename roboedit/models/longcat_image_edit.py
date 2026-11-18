"""LongCat-Image-Edit (diffusers LongCatImageEditPipeline), one input image; the pipeline sizes from its input."""
import torch

from .common import seed_everything


class LongCatImageEdit:
    name = "longcat-image-edit"
    max_input_images = 1

    def __init__(self):
        from diffusers import LongCatImageEditPipeline
        self.pipe = LongCatImageEditPipeline.from_pretrained("meituan-longcat/LongCat-Image-Edit",
                                                             torch_dtype=torch.bfloat16).to("cuda")

    @torch.inference_mode()
    def edit(self, prompt, images, current, seed):
        return self.pipe(prompt=prompt, image=images, generator=seed_everything(seed), num_inference_steps=50,
                         guidance_scale=4.5, negative_prompt="").images[0]
