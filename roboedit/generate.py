"""Generate a model's outputs for every applicable experiment of the dataset.

    python -m roboedit.generate --model qwen-image-edit --data data/RoboEdit --out runs/qwen-image-edit [--cases ID ...]

Every model gets the same prompt (generation_prompt). Existing outputs are kept, so a rerun continues where the last
one stopped. Chains are self chains: each turn edits the model's own previous output, never a recorded target.
"""
import argparse
from datetime import datetime
from pathlib import Path
import time

from PIL import Image

from .data import Run, load_cases
from .models import model_class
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
    print(case["id"], ex["id"], record["elapsed_s"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cases", nargs="+")
    a = p.parse_args()
    model = model_class(a.model)()
    run = Run(Path(a.out))
    for case in load_cases(a.data, model.max_input_images, case_ids=a.cases):
        # Experiments are in dependency order, so a chain turn's predecessor exists when it runs.
        for ex in case["experiments"]:
            if ex["applicable"] and not run.output(case["id"], ex["id"]).exists():
                generate(model, run, case, ex)


if __name__ == "__main__":
    main()
