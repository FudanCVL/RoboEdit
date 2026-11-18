"""The dataset (cases/, criteria/, frames/) and a run directory (one model's outputs, judgments and scores).

A run directory holds output/<case>/<experiment>.png, each with its generation record in the PNG text chunk "roboedit",
judgments/<case>/<experiment>[@k].json (.failed when the judge's answer is unusable) and scores.json.
An output or judgment is done once its file exists.
"""
from dataclasses import dataclass
import json
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .tasks import TASKS


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_cases(data, max_input_images=None, tasks=None, case_ids=None):
    """The dataset's cases with their experiments; an experiment needing more images than max_input_images
    (None = unlimited) is not applicable. Observation paths become absolute."""
    data = Path(data)
    result = []
    for path in sorted((data / "cases").glob("*.json")):
        if case_ids and path.stem not in case_ids:
            continue
        case = read_json(path)
        if tasks and case["direction"] not in tasks:
            continue
        case["experiments"] = TASKS[case["direction"]].split(case, max_input_images)
        for o in case["observations"]:
            o["path"] = str(data / o["path"])
        result.append(case)
    return result


# Quality dimensions are the same for every step.
QUALITY_CRITERIA = {
    "I": "Preserve the identities, visible appearances and counts of current-scene objects and operator, except for "
         "explicitly required edits. Do not substitute demonstration objects for query objects.",
    "E": "Keep the visible operator anatomy and gripper structure physically coherent. Allow ordinary occlusion and "
         "pre-existing framing; do not require hidden fingers or offscreen limbs to be revealed.",
    "P": "Maintain physically plausible contact and support for this operation. Apply the verified contact, release, "
         "grasp and support state in the task solution and visual review; never infer grasp just from proximity.",
    "S": "Keep unrelated current scene contents, lighting and the designated camera role. Preserve the existing "
         "wrist-camera relationship and task-required camera motion; do not copy a different camera or historical "
         "scene.",
}


def criteria(data, case):
    """The human-verified criteria of a case, in the shape the judge reads. The dataset keeps per step only the
    solution: the goal G and its one fact."""
    c = read_json(Path(data) / "criteria" / (case["id"] + ".json"))
    task = TASKS[case["direction"]]
    steps = {}
    for key, s in c["steps"].items():
        judged, facts = {}, []
        if task.step_goal:
            judged["G"] = s["solution_en"]
            facts = [dict(id="G1", dimension="G", statement=s["solution_en"], tags=["goal"])]
        steps[key] = dict(criteria=judged | QUALITY_CRITERIA, facts=facts)
    return dict(id=c["id"], steps=steps, joint=task.joint(c["steps"]))


@dataclass(frozen=True)
class Run:
    root: Path

    def output(self, case_id, experiment_id):
        return Path(self.root) / "output" / case_id / (experiment_id + ".png")

    def judgment(self, request_id, suffix=".json"):
        """Request IDs are <case>/<experiment>; an unusable judgment leaves <experiment>.failed instead."""
        return Path(self.root) / "judgments" / (request_id + suffix)

    def judged(self, request_id):
        return self.judgment(request_id).exists() or self.judgment(request_id, ".failed").exists()

    def record(self, case_id, experiment_id):
        """The generation record of an output (PNG metadata), or None while it is pending."""
        png = self.output(case_id, experiment_id)
        if not png.exists():
            return None
        with Image.open(png) as image:
            return dict(json.loads(image.info["roboedit"]), output=str(png))

    def save_output(self, case_id, experiment_id, image, record):
        """Write the output PNG with its record; written to a temporary name first, so a crash leaves no partial output."""
        path = self.output(case_id, experiment_id)
        info = PngInfo()
        info.add_text("roboedit", json.dumps(record))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        image.save(tmp, format="PNG", pnginfo=info)
        tmp.replace(path)
