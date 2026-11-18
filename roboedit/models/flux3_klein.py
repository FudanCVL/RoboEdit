"""FLUX.3 Image Klein (distilled) through the diffusers Flux3 modular pipeline, at most 10 input images.

The model card requires its prompt upsampler (flux-3-image-klein-pup, greedy, references attached); the pipeline's
first step runs it on the benchmark prompt."""
import torch

from .common import canvas, seed_everything

REPO = "black-forest-labs/flux-3-image-klein"
UPSAMPLER = "black-forest-labs/flux-3-image-klein-pup"


class Flux3Klein:
    name = "flux-3-image-klein"
    max_input_images = 10

    def __init__(self):
        from diffusers import AutoencoderKLFlux2, Flux3Transformer2DModel, ModularPipeline
        from transformers import (AutoProcessor, Qwen3_5ForConditionalGeneration, Qwen3VLForConditionalGeneration,
                                  Qwen3VLProcessor)
        bf16 = dict(torch_dtype=torch.bfloat16)
        self.pipe = ModularPipeline.from_pretrained(REPO)
        self.pipe.update_components(
            text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(REPO, subfolder="text_encoder", **bf16),
            tokenizer=Qwen3VLProcessor.from_pretrained(REPO, subfolder="text_encoder"),
            transformer=Flux3Transformer2DModel.from_pretrained(REPO, subfolder="transformer", **bf16),
            vae=AutoencoderKLFlux2.from_pretrained(REPO, subfolder="vae", **bf16),
            prompt_upsampler=Qwen3_5ForConditionalGeneration.from_pretrained(UPSAMPLER, **bf16).eval(),
            prompt_upsampler_processor=AutoProcessor.from_pretrained(UPSAMPLER))
        self.pipe.load_components(names=["scheduler", "image_processor"])
        self.pipe.to("cuda")

    @torch.inference_mode()
    def edit(self, prompt, images, current, seed):
        width, height = canvas(images[current].size, 16)
        out = self.pipe(prompt=prompt, image=images, width=width, height=height, generator=seed_everything(seed),
                        num_inference_steps=16, output=["images", "prompt"])
        return out["images"][0]
