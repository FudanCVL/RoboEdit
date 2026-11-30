"""Generate a model's outputs for every applicable experiment of the dataset.

    python scripts/generate.py --model qwen-image-edit --data data/RoboEdit --out runs/qwen-image-edit [--cases ID ...]

Existing outputs are kept, so a rerun continues where the last one stopped. Experiments that need more input images
than the model takes are skipped.
"""
import argparse
from pathlib import Path

from roboedit.data import Run, load_cases
from roboedit.generate import generate
from roboedit.models import model_class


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
                record = generate(model, run, case, ex)
                print(case["id"], ex["id"], record["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
