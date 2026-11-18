"""Judge a run's outputs, then aggregate the judgments into <run>/scores.json.

    export OPENAI_API_KEY=...   # and OPENAI_BASE_URL for another OpenAI-compatible endpoint (e.g. a vLLM server)
    python -m roboedit.evaluate --data data/RoboEdit --model qwen-image-edit --run runs/qwen-image-edit \
        --judge-model gpt-6.1-sol

Existing judgments are kept, so a rerun only judges what is missing; --workers 0 only aggregates. Sample k > 0
(--samples) is judged with seed 42 + k into <experiment>@k.json; case and summary scores are means over the samples.
An answer that is cut off or not valid JSON leaves <experiment>.failed (delete it to retry) and its run stays unscored.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from openai import OpenAI

from .data import Run, load_cases, read_json, save_json
from .models import model_class
from .judge import GROUP, aggregate, average, judge, packet, requests


def sample_id(request_id, k):
    return request_id + (f"@{k}" if k else "")


def judge_all(run, reqs, args):
    client = OpenAI(timeout=1800)

    def one(req, k):
        key = sample_id(req["id"], k)
        row = judge(client, args.judge_model, args.reasoning_effort, req, 42 + k)
        if row is None:
            save_json(run.judgment(key, ".failed"), dict(reason="Judge answer cut off or not valid JSON"))
        else:
            save_json(run.judgment(key), row)
        print("JUDGED", key, "failed" if row is None else "", flush=True)

    todo = [(q, k) for q in reqs for k in range(args.samples) if not run.judged(sample_id(q["id"], k))]
    print(len(todo), "judgments to make", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in [pool.submit(one, q, k) for q, k in todo]:
            future.result()


def report(run, p, samples):
    judged = [{} for _ in range(samples)]
    for q in requests(p):
        for k in range(samples):
            path = run.judgment(sample_id(q["id"], k))
            if path.exists():
                judged[k][q["id"]] = read_json(path)
    per_sample = [aggregate(p, rows) for rows in judged]
    for scores in per_sample:
        for summary in scores["summary"]:
            values = [r["score"] for r in scores["cases"] if r["score"] is not None and all(r[k] == summary[k] for k in GROUP)]
            summary["preview_score_0_100"] = mean(values) if values else None
            summary["measured_cases"] = len(values)
    scores = average(per_sample)
    for summary, *rows in zip(scores["summary"], *(s["summary"] for s in per_sample)):
        summary["status"] = "complete" if summary["score_0_100"] is not None else "incomplete"
        summary["sample_preview_0_100"] = [r["preview_score_0_100"] for r in rows]
    save_json(run.root / "scores.json", scores)
    for s in scores["summary"]:
        print(f"{s['task']:<10} {s['condition'] or '':<11} score {s['score_0_100']}  "
              f"(measured {s['measured_cases']}/{s['scheduled_cases']} cases, per sample {s['sample_preview_0_100']})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--judge-model", default="gpt-6.1-sol")
    p.add_argument("--reasoning-effort", default="medium")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cases", nargs="+")
    a = p.parse_args()
    run = Run(Path(a.run))
    # The model's input limit decides which runs are judged, as in generation; its weights are not loaded.
    pk = packet(a.data, run, load_cases(a.data, model_class(a.model).max_input_images, case_ids=a.cases))
    if a.workers:
        judge_all(run, requests(pk), a)
    report(run, pk, a.samples)


if __name__ == "__main__":
    main()
