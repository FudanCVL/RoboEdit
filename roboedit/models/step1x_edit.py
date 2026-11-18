"""Step1X-Edit v1.2 (Step1XEditPipelineV1P2) with its thinking and reflection modes, one input image.

The pipeline is not in diffusers main yet; install the branch its model card names:
pip install git+https://github.com/Peyton-Chen/diffusers.git@step1xedit_v1p2
"""
import torch

from .common import seed_everything


class Step1XEdit:
    name = "step1x-edit"
    max_input_images = 1

    def __init__(self):
        from diffusers import Step1XEditPipelineV1P2
        self.pipe = Step1XEditPipelineV1P2.from_pretrained("stepfun-ai/Step1X-Edit-v1p2",
                                                           torch_dtype=torch.bfloat16).to("cuda")

    @torch.inference_mode()
    def edit(self, prompt, images, current, seed):
        result = self.pipe(image=images[current], prompt=prompt, generator=seed_everything(seed), num_inference_steps=50,
                           true_cfg_scale=6.0, enable_thinking_mode=True, enable_reflection_mode=True, max_try_cnt=3)
        return result.final_images[0]
