"""Judge requests against the dataset's criteria, the judge call (any OpenAI-compatible chat completions endpoint) and
the aggregation of judgments into scores (each task scores its own runs, tasks.py)."""
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import mean

from openai import OpenAI
from PIL import Image

from .data import criteria, read_json, save_json
from .tasks import TASKS

PROMPT = (Path(__file__).parent / "judge_prompt.md").read_text()


# Requests


def case_runs(data, run, case):
    """The judged runs of a case: one per condition, each with its steps (an output and its evidence)."""
    task = TASKS[case["direction"]]
    c = criteria(data, case)
    for condition, experiments in task.judged(case):
        if not all(e["applicable"] for e in experiments):
            continue
        unit = dict(id=case["id"] + (f"/{condition}" if condition else ""), task=case["direction"],
                    condition=condition, case_id=case["id"], steps=[])
        for ex in experiments:
            rec = run.record(case["id"], ex["id"])
            ann = c["steps"][task.step_key(case, ex)]
            unit["steps"].append(dict(id=ex["id"].rsplit("/", 1)[-1], instruction=ex["instruction"],
                criteria=ann["criteria"], facts=ann["facts"], candidate=rec and rec["output"],
                evidence=task.evidence(case, ex), generator_inputs=rec and rec["inputs"]))
        task.finish(unit, c, experiments)
        yield unit


def packet(data, run, cases):
    runs = [unit for case in cases for unit in case_runs(data, run, case)]
    groups = defaultdict(list)
    for unit in runs:
        groups[(unit["task"], unit["condition"])].append(unit["case_id"])
    comparisons = [dict(task=t, condition=c, case_ids=list(dict.fromkeys(ids))) for (t, c), ids in groups.items()]
    return dict(runs=runs, comparisons=comparisons)


def requests(packet):
    return [q for unit in packet["runs"] for q in TASKS[unit["task"]].requests(unit)]


def fields(properties):
    return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)


def image_content(images):
    """Each distinct image once with its roles. An image with more pixels than the request's recorded target is
    downscaled to the target's pixel count, aspect ratio kept, so the judged resolution does not depend on the model's
    output canvas; smaller images are sent as they are."""
    roles = defaultdict(list)
    for item in images:
        roles[item["path"]].append(item["id"])
    budget = 0
    for item in images:
        if item["id"].endswith("recorded_target_reference"):
            with Image.open(item["path"]) as image:
                budget = max(budget, image.width * image.height)
    result = []
    for path, names in roles.items():
        result.append(dict(type="text", text="Image roles: " + ", ".join(names)))
        mime = "image/jpeg" if Path(path).suffix.lower() in (".jpg", ".jpeg") else "image/png"
        data = Path(path).read_bytes()
        with Image.open(path) as image:
            scale = math.sqrt(budget / (image.width * image.height))
            if scale < 1:
                buffer = BytesIO()
                image.convert("RGB").resize((round(image.width * scale), round(image.height * scale)),
                                            Image.LANCZOS).save(buffer, format="PNG")
                data, mime = buffer.getvalue(), "image/png"
        result.append(dict(type="image_url", image_url=dict(url=f"data:{mime};base64," + base64.b64encode(data).decode())))
    return result


def judge_input(req):
    """The messages of one judge request (the prompt, the images, the request without images) and the strict JSON
    schema of its answer."""
    sample = {k: v for k, v in req.items() if k != "images"}
    sample["id"] = "sample-0000"
    content = image_content(req["images"])
    content.append(dict(type="text", text=json.dumps(sample, ensure_ascii=False)))
    rating = fields(dict(score=dict(type="integer", minimum=1, maximum=5), evidence=dict(type="string", minLength=1)))
    fact = fields(dict(answer=dict(type="integer", enum=[0, 1]), evidence=dict(type="string", minLength=1)))
    schema = fields(dict(ratings=fields({k: rating for k in req["criteria"]}),
                         facts=fields({f["id"]: fact for f in req["facts"]})))
    return dict(messages=[dict(role="system", content=PROMPT), dict(role="user", content=content)],
                response_format=dict(type="json_schema", json_schema=dict(name="roboedit_judgment", strict=True, schema=schema)))


def judge(client, model, reasoning_effort, req, seed):
    """The judgment row, or None when the answer is cut off or not valid JSON."""
    response = client.chat.completions.create(model=model, reasoning_effort=reasoning_effort, seed=seed,
                                              **judge_input(req))
    choice = response.choices[0]
    if choice.finish_reason != "stop" or not choice.message.content:
        return None
    try:
        row = json.loads(choice.message.content)
    except json.JSONDecodeError:
        return None
    return dict(row, judge_model=model, usage=response.usage.model_dump())


# Aggregation


GROUP = ("task", "condition")


def matches(row, comparison):
    return all(row[key] == comparison[key] for key in GROUP)


def case_macro(rows, case_ids, value_of):
    """A diagnostic is unavailable for a case while any of its runs is unassessed."""
    values = []
    for case_id in case_ids:
        items = [value_of(r) for r in rows if r["case_id"] == case_id]
        if items and all(v is not None for v in items):
            values.append(mean(items))
    return {"mean": mean(values) if values else None, "measured_cases": len(values), "scheduled_cases": len(case_ids)}


def average(samples):
    """The mean of sample-wise aggregates: numbers are averaged (None while any sample lacks one), the rest (IDs,
    names) is the same in every sample."""
    first = samples[0]
    if any(s is None for s in samples):
        return None
    if isinstance(first, dict):
        return {k: average([s.get(k) for s in samples]) for k in dict.fromkeys(k for s in samples for k in s)}
    if isinstance(first, list):
        return [average(list(items)) for items in zip(*samples)]
    if all(type(s) in (int, float) for s in samples):
        return mean(samples)
    return first


def aggregate(packet, judged):
    """judged: judgment rows of one sample, keyed by request ID."""
    results = [TASKS[r["task"]].score(r, judged) for r in packet["runs"]]
    cases, summary = [], []
    for comparison in packet["comparisons"]:
        rows = [r for r in results if matches(r, comparison)]
        case_ids = comparison["case_ids"]
        for case_id in case_ids:
            scores = [r["score"] for r in rows if r["case_id"] == case_id]
            cases.append({**{k: comparison[k] for k in GROUP}, "case_id": case_id,
                          "score": mean(scores) if all(s is not None for s in scores) else None})
        totals = [r["score"] for r in cases if matches(r, comparison)]
        complete = all(v is not None for v in totals)
        dimensions = sorted({a for r in rows for a in r["dimensions"]})
        metrics = sorted({a for r in rows for a in r["diagnostics"]})
        item = {**{k: comparison[k] for k in GROUP}, "status": "complete" if complete else "incomplete",
                "score_0_100": mean(totals) if complete else None, "scheduled_cases": len(case_ids),
                "scheduled_runs": len(rows), "unresolved_runs": sum(r["score"] is None for r in rows),
                "dimensions_0_1": {a: case_macro(rows, case_ids, lambda r: r["dimensions"].get(a)) for a in dimensions},
                "diagnostics": {a: case_macro(rows, case_ids, lambda r: r["diagnostics"].get(a)) for a in metrics}}
        if any("chain_length" in r for r in rows):
            curves = []
            for length in sorted({len(r["steps"]) for r in rows}):
                subset = [r for r in rows if len(r["steps"]) == length]
                ids = list(dict.fromkeys(r["case_id"] for r in subset))
                for turn in range(length):
                    value = case_macro(subset, ids, lambda r: r["steps"][turn]["score"])
                    curves.append({"chain_length": length, "turn": turn + 1, **value})
            item["turn_score_curves"] = curves
        summary.append(item)
    contrasts = []
    for name, task in TASKS.items():
        if not task.contrast:
            continue
        positive, baseline, label = task.contrast
        by_condition = {c: {r["case_id"]: r["score"] for r in cases if r["task"] == name and r["condition"] == c}
                        for c in (positive, baseline)}
        common = sorted(by_condition[positive].keys() & by_condition[baseline].keys())
        if not common:
            continue
        complete = all(by_condition[c][k] is not None for c in (positive, baseline) for k in common)
        contrasts.append({"task": name, "name": label, "matched_case_ids": common, "gain_score_points":
                          mean(by_condition[positive][k] - by_condition[baseline][k] for k in common) if complete else None})
    return {"runs": results, "cases": cases, "summary": summary, "contrasts": contrasts}


# A run's judging and scores


def sample_id(request_id, k):
    """Sample k > 0 of a request is judged with seed 42 + k into <experiment>@k.json."""
    return request_id + (f"@{k}" if k else "")


def judge_run(run, reqs, judge_model, reasoning_effort="medium", samples=1, workers=8):
    """Judge every request sample that has no judgment yet. An answer that is cut off or not valid JSON leaves
    <experiment>.failed (delete it to retry)."""
    client = OpenAI(timeout=1800)

    def one(req, k):
        key = sample_id(req["id"], k)
        row = judge(client, judge_model, reasoning_effort, req, 42 + k)
        if row is None:
            save_json(run.judgment(key, ".failed"), dict(reason="Judge answer cut off or not valid JSON"))
        else:
            save_json(run.judgment(key), row)
        print("JUDGED", key, "failed" if row is None else "", flush=True)

    todo = [(q, k) for q in reqs for k in range(samples) if not run.judged(sample_id(q["id"], k))]
    print(len(todo), "judgments to make", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(one, q, k) for q, k in todo]:
            future.result()


def score_run(run, packet, samples=1):
    """Aggregate each sample's judgments, average the samples into <run>/scores.json and return it."""
    judged = [{} for _ in range(samples)]
    for q in requests(packet):
        for k in range(samples):
            path = run.judgment(sample_id(q["id"], k))
            if path.exists():
                judged[k][q["id"]] = read_json(path)
    per_sample = [aggregate(packet, rows) for rows in judged]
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
    return scores
