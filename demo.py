"""Edit one RoboEdit case with a model, judge the outputs once and print the case score.

    export OPENAI_API_KEY=...   # and OPENAI_BASE_URL for another OpenAI-compatible endpoint
    python demo.py --data data/RoboEdit --case candidate-scout-0040 --model qwen-image-edit

Outputs, judgments and scores.json go to runs/demo/<model>.
"""
import argparse
from pathlib import Path

from roboedit.data import Run, load_cases
from roboedit.generate import generate
from roboedit.judge import judge_run, packet, requests, score_run
from roboedit.models import model_class


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--model", default="qwen-image-edit")
    p.add_argument("--judge-model", default="gpt-6.1-sol")
    a = p.parse_args()
    model = model_class(a.model)()
    run = Run(Path("runs/demo") / a.model)
    cases = load_cases(a.data, model.max_input_images, case_ids=[a.case])
    case = cases[0]
    print(f"{case['id']}: {case['direction']} task, {len(case['experiments'])} experiments")
    for ex in case["experiments"]:
        if ex["applicable"]:
            record = generate(model, run, case, ex)
            print(f"\n[{ex['id']}] {run.output(case['id'], ex['id'])}\n{record['prompt']}")
    pk = packet(a.data, run, cases)
    judge_run(run, requests(pk), a.judge_model)
    print()
    for s in score_run(run, pk)["summary"]:
        print(f"{s['task']} {s['condition'] or ''}: score {s['score_0_100']:.1f} / 100")


if __name__ == "__main__":
    main()
