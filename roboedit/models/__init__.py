"""Model backends. A model is an object with

    name: str
    max_input_images: int | None   # experiments needing more images are not applicable (None = unlimited)
    edit(prompt, images, current, seed) -> PIL.Image

images are the RGB input images in prompt order and images[current] is the image to edit. Return the edited image at
the model's native canvas closest to images[current] (keep its aspect ratio; never stretch or crop).

Add a model: write a module here and register its class in MODELS ("module:Class", imported only when used).
"""
import importlib

MODELS = {"identity": "identity:Identity", "qwen-image-edit": "qwen_image_edit:QwenImageEdit"}


def model_class(name):
    module, cls = MODELS[name].split(":")
    return getattr(importlib.import_module("." + module, __name__), cls)
