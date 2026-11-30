"""The generation prompt and one experiment's generation. Every model gets the same prompt; a chain turn edits the
model's own previous output, never a recorded target."""
from datetime import datetime
import time

from PIL import Image

from .tasks import TASKS

CURRENT_ROLES = ("current", "current_generated")
SEED = 42


def generation_prompt(case, ex, inputs):
    """The input images in order, the edit, then the case instruction. One prompt for every model."""
    task = TASKS[case["direction"]]
    lines = [f"Image {i}: {task.label(item)}." for i, item in enumerate(inputs, 1)]
    if ex["condition"] and ex["condition"] == task.withheld:
        lines.append(f"No {task.context_image}s are provided.")
    current = next(i for i, item in enumerate(inputs, 1) if item["role"] in CURRENT_ROLES)
    target = f"Image {current}"
    text = f"Edit {target} to show the scene right after the instruction below is carried out. Return one image from the same camera."
    if len(inputs) > 1:
        text += f" Use the other images only for what the instruction needs, and do not copy their scenes into {target}."
    text += (" Keep everything the instruction does not change: the robot or person, the objects, the background and "
             "the lighting. Keep contact and support physically plausible.")
    return "\n".join(lines) + "\n\n" + text + "\n\nInstruction: " + ex["instruction"]


def generate(model, run, case, ex):
    """Edit one experiment and save the output with its generation record; returns the record."""
    inputs = TASKS[case["direction"]].inputs(case, ex, run)
    current = next(i for i, item in enumerate(inputs) if item["role"] in CURRENT_ROLES)
    prompt = generation_prompt(case, ex, inputs)
    images = [Image.open(item["path"]).convert("RGB") for item in inputs]
    started = time.monotonic()
    image = model.edit(prompt, images, current, SEED)
    record = dict(model=model.name, inputs=inputs, prompt=prompt, seed=SEED, input_size=list(images[current].size),
                  output_size=list(image.size), elapsed_s=round(time.monotonic() - started, 3),
                  finished_at=datetime.now().astimezone().isoformat())
    run.save_output(case["id"], ex["id"], image, record)
    return record
