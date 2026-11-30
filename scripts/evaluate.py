"""Judge a run's outputs, then aggregate the judgments into <run>/scores.json.

    export OPENAI_API_KEY=...   # and OPENAI_BASE_URL for another OpenAI-compatible endpoint
    python scripts/evaluate.py --data data/RoboEdit --run runs/qwen-image-edit --samples 3 [--max-input-images 10]

Pass the model's input-image limit as in generation (none = unlimited): experiments above it are not judged. Existing
judgments are kept, so a rerun only judges what is missing; --workers 0 only aggregates. Case and summary scores are
means over the samples. The paper judges every output three times with GPT-6.1-sol at medium reasoning
effort.
"""
import argparse
from pathlib import Path

from roboedit.data import Run, load_cases
from roboedit.judge import judge_run, packet, requests, score_run


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--judge-model", default="gpt-6.1-sol")
    p.add_argument("--reasoning-effort", default="medium")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-input-images", type=int)
    p.add_argument("--cases", nargs="+")
    a = p.parse_args()
    run = Run(Path(a.run))
    pk = packet(a.data, run, load_cases(a.data, a.max_input_images, case_ids=a.cases))
    if a.workers:
        judge_run(run, requests(pk), a.judge_model, a.reasoning_effort, a.samples, a.workers)
    for s in score_run(run, pk, a.samples)["summary"]:
        print(f"{s['task']:<10} {s['condition'] or '':<11} score {s['score_0_100']}  "
              f"(measured {s['measured_cases']}/{s['scheduled_cases']} cases, per sample {s['sample_preview_0_100']})")


if __name__ == "__main__":
    main()
