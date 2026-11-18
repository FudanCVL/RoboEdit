"""The five RoboEdit tasks. Each class holds everything that differs by task: the experiment split, a dependent
step's inputs, the judged conditions and their evidence, the judge requests and the score of a judged run.
Generic code only calls TASKS[case["direction"]]."""
import re
from statistics import mean

QUALITY = ("I", "E", "P", "S")


class Task:
    """An experiment's ID is its step (edit, turnN, viewN), under its condition for tasks with conditions
    (no-history/turn1); a judge request ID is <case>/<experiment ID>, and a judged run is <case>[/<condition>]."""
    withheld = None  # the context-withheld control condition; its prompt says so
    labels = {"current": "the current scene", "current_generated": "the current scene"}  # input names in the prompt
    contrast = None  # (positive, baseline, name): the paired condition gain in scores.json
    step_goal = True  # each step is judged on its goal (G); multiview judges it jointly instead

    # Generation

    def split(self, case, limit):
        """The case's experiments; an experiment needing more images than the model's input limit is not applicable."""
        observations = case["observations"]
        obs = {f["id"]: f for f in observations}
        result = []

        def observation_id(role, view=None):
            (match,) = [f["id"] for f in observations if f["role"] == role and view in (None, f["view"])]
            return match

        def add(eid, condition, inputs, target, index=0, turn=1, dependency=None, history=(), view=None,
                capacity=None, current=None):
            current = inputs[-1] if current is None else current
            needed = len(inputs) if capacity is None else capacity
            result.append(dict(id=eid, condition=condition, inputs=inputs,
                input_roles=["current" if k == current else obs[k]["role"] for k in inputs],
                current_index=inputs.index(current), target=target, turn=turn, dependency=dependency,
                history_inputs=list(history), view_id=view, instruction=case["instructions"][index],
                applicable=limit is None or limit >= needed))

        self.plan(case, obs, observation_id, add)
        return result

    def label(self, item):
        """The input image's name in the generation prompt."""
        return self.labels[item["role"]]

    def inputs(self, case, ex, run):
        """Actual generator inputs; a dependent step uses this model's own earlier output, never a target."""
        observations = {o["id"]: o for o in case["observations"]}
        inputs = [dict(path=observations[oid]["path"], role=role, observation_id=oid, view=observations[oid]["view"])
                  for oid, role in zip(ex["inputs"], ex["input_roles"])]
        if not ex["dependency"]:
            return inputs
        view = observations[ex["inputs"][ex["current_index"]]]["view"]
        current = dict(path=str(run.output(case["id"], ex["dependency"])), role="current_generated",
                       generation=ex["dependency"], view=view)
        return self.dependent_inputs(case, ex, run, observations, current, view)

    # Judging

    def step_key(self, case, ex):
        """The experiment's step in the dataset criteria."""
        return "output"

    def judged(self, case):
        """(condition, its experiments) per judged run of the case."""
        for condition in dict.fromkeys(e["condition"] for e in case["experiments"]):
            yield condition, [e for e in case["experiments"] if e["condition"] == condition]

    def anchor(self, case, ex):
        return ex["inputs"][ex["current_index"]]

    def evidence(self, case, ex):
        obs = {o["id"]: o for o in case["observations"]}
        return [dict(id="identity_anchor", path=obs[self.anchor(case, ex)]["path"]),
                dict(id="recorded_target_reference", path=obs[ex["target"]]["path"])]

    def joint(self, steps):
        """Run-level criteria from the dataset steps (the multiview joint)."""
        return None

    def finish(self, unit, criteria, experiments):
        """Add run-level judging data (the multiview joint)."""

    def requests(self, run):
        for step in run["steps"]:
            if step["candidate"] is None:
                continue
            generator_images = [{"id": f"generator_input_{i}_{item['role']}", "path": item["path"]}
                                for i, item in enumerate(step["generator_inputs"])]
            yield {"id": run["id"] + "/" + step["id"], "task": run["task"], "instruction": step["instruction"],
                   "images": step["evidence"] + generator_images + [{"id": "candidate", "path": step["candidate"]}],
                   "criteria": step["criteria"], "facts": step["facts"]}

    # Scoring

    def step_score(self, dimensions, quality):
        return 100 * dimensions["G"] * quality

    def rate(self, run, step, judged):
        result = {"id": step["id"], "score": None, "quality": None, "dimensions": None}
        rid = run["id"] + "/" + step["id"]
        if step["candidate"] is None:
            return {**result, "status": "generation_pending"}
        if rid not in judged:
            return {**result, "status": "judge_pending"}
        dimensions = {a: (v["score"] - 1) / 4 for a, v in judged[rid]["ratings"].items()}
        quality = mean(dimensions[a] for a in QUALITY if a in dimensions)
        return {**result, "status": "scored", "dimensions": dimensions, "quality": quality,
                "score": self.step_score(dimensions, quality)}

    def total(self, result, run, steps, judged):
        if all(s["score"] is not None for s in steps):
            result.update(status="scored", score=mean(s["score"] for s in steps))

    def reports_last_step(self, steps):
        """Whether the run reports its last step's score and its length (turn curves)."""
        return False

    def score(self, run, judged):
        result = {k: run[k] for k in ("id", "task", "condition", "case_id")}
        steps = [self.rate(run, s, judged) for s in run["steps"]]
        result.update(score=None, status="incomplete", steps=steps, diagnostics={"quality": None}, dimensions={})
        self.total(result, run, steps, judged)
        for axis in ("G", *QUALITY):
            values = [s["dimensions"][axis] for s in steps if s["dimensions"] is not None and axis in s["dimensions"]]
            if values:
                result["dimensions"][axis] = mean(values)
        qualities = [s["quality"] for s in steps if s["quality"] is not None]
        if qualities:
            result["diagnostics"]["quality"] = mean(qualities)
        if self.reports_last_step(steps):
            result["diagnostics"]["final_score"] = steps[-1]["score"]
            result["chain_length"] = len(steps)
        return result


class Single(Task):
    """Edit one real image."""

    def plan(self, case, obs, observation_id, add):
        add("edit", None, [observation_id("query_input")], observation_id("recorded_target"))


class Multiview(Task):
    """Edit every camera view with all views as input; judged per view, then jointly for consistency."""
    step_goal = False
    labels = {**Task.labels, "query_input": "the same moment"}
    # The cameras of the multiview cases; hand_left and hand_right are wrist-mounted.
    cameras = {"cam_high": "high camera", "cam_left_wrist": "left wrist camera", "cam_right_wrist": "right wrist camera",
               "head": "head camera", "hand_left": "left wrist camera", "hand_right": "right wrist camera"}

    def label(self, item):
        return f"{self.labels[item['role']]}, from the {self.cameras[item['view'].removeprefix('observation.images.')]}"

    def plan(self, case, obs, observation_id, add):
        currents = [f["id"] for f in case["observations"] if f["role"] == "query_input"]
        views = case.get("instruction_views", [])
        for n, current in enumerate(currents):
            view = obs[current]["view"]
            index = views.index(view) if views else 0
            target = observation_id("recorded_target", view)
            add(f"view{n}", None, currents, target, index, view=view, current=current)
        case["camera_views"] = [obs[k]["view"] for k in currents]

    def step_key(self, case, ex):
        return "view" + str(case["camera_views"].index(ex["view_id"]))

    def joint(self, steps):
        # Views with the same solution state it once.
        goal = " ".join(dict.fromkeys(s["solution_en"] for s in steps.values()))
        return {"criteria": {
            "G": "Evaluate the same physical operation jointly across all camera views: " + goal,
            "C1": "Commonly visible entities retain mutually compatible identities and counts across candidate views.",
            "C2": "Candidate views describe mutually compatible positions, contact, support and action stage; camera "
                  "projection alone is not a contradiction."}, "facts": []}

    def finish(self, unit, criteria, experiments):
        unit["joint"] = {**criteria["joint"], "instruction": "\n".join(e["instruction"] for e in experiments)}

    def requests(self, run):
        if any(s["candidate"] is None for s in run["steps"]):
            return
        yield from super().requests(run)
        images = []
        for step in run["steps"]:
            images += [{"id": step["id"] + "_" + i["id"], "path": i["path"]} for i in step["evidence"]]
            images += [{"id": step["id"] + "_generator_input_" + str(i) + "_" + item["role"], "path": item["path"]}
                       for i, item in enumerate(step["generator_inputs"])]
        images += [{"id": s["id"] + "_candidate", "path": s["candidate"]} for s in run["steps"]]
        yield {"id": run["id"] + "/joint", "task": "multiview_joint", "images": images, **run["joint"]}

    def step_score(self, dimensions, quality):
        return None

    def total(self, result, run, steps, judged):
        result["diagnostics"]["consistency"] = None
        joint = judged.get(run["id"] + "/joint")
        if all(s["status"] == "scored" for s in steps) and joint is not None:
            dims = {a: (v["score"] - 1) / 4 for a, v in joint["ratings"].items()}
            quality = mean(s["quality"] for s in steps)
            consistency = mean([dims["C1"], dims["C2"]])
            result.update(status="scored", score=100 * dims["G"] * consistency * quality)
            result["dimensions"].update(dims)
            result["diagnostics"].update(quality=quality, consistency=consistency)


class Sequential(Task):
    """A task over rounds from one initial state; state_observations are the initial image and each round's target."""
    role = None

    def states(self, case, observation_id):
        current = observation_id(self.role)
        targets = ([observation_id("recorded_target")] if case["rounds"] == 1 else
                   [observation_id(f"step_{n}_recorded_target") for n in range(1, case["rounds"] + 1)])
        case["state_observations"] = [current, *targets]
        return current, targets

    def step_key(self, case, ex):
        return "turn" + str(ex["turn"]) if case["rounds"] > 1 else "output"


class Chain(Sequential):
    """Multi-turn editing: each turn edits the model's own previous output."""
    role = "initial_input"
    labels = {**Task.labels, "initial_reference": "the original scene, before step 1"}

    def label(self, item):
        if item["role"] == "earlier_generated":
            return "the scene after step " + item["generation"].removeprefix("turn")
        return super().label(item)

    def plan(self, case, obs, observation_id, add):
        current, targets = self.states(case, observation_id)
        add("turn1", None, [current], targets[0])
        for n in range(2, case["rounds"] + 1):
            add(f"turn{n}", None, [current], targets[n-1], n-1, n, dependency=f"turn{n-1}", capacity=case["rounds"])

    def dependent_inputs(self, case, ex, run, observations, current, view):
        # Latest generation, the initial real image, then every earlier generation.
        initial = observations[case["state_observations"][0]]
        earlier = [dict(path=str(run.output(case["id"], f"turn{n}")), role="earlier_generated", generation=f"turn{n}",
                        view=view) for n in range(1, ex["turn"] - 1)]
        return [current, dict(path=initial["path"], role="initial_reference", observation_id=initial["id"], view=view),
                *earlier]

    def step_key(self, case, ex):
        return "turn" + str(ex["turn"])

    def anchor(self, case, ex):
        return case["state_observations"][0]

    def reports_last_step(self, steps):
        return True


class Context(Sequential):
    """Editing with and without context images (history or demonstrations) under one action."""
    context_image = None  # how the instructions name a context image: historical image 2, reference image 1

    def label(self, item):
        if item["role"] in self.labels:
            return self.labels[item["role"]]
        number = re.fullmatch(r"[a-z]+_(?:(\d+)_)?input", item["role"])[1]
        return f"{self.context_image} {number}" if number else f"the {self.context_image}"

    def plan(self, case, obs, observation_id, add):
        current, targets = self.states(case, observation_id)
        refs = [f["id"] for f in case["observations"] if f["role"].endswith("input") and f["id"] != current]
        for condition, references in (self.withheld, []), (self.provided, refs):
            for n, target in enumerate(targets, 1):
                add(f"{condition}/turn{n}", condition, [*references, current], target, n-1, n,
                    dependency=f"{condition}/turn{n-1}" if n > 1 else None, history=references)

    def dependent_inputs(self, case, ex, run, observations, current, view):
        references = [dict(path=observations[oid]["path"], role=observations[oid]["role"],
                           observation_id=oid, view=observations[oid]["view"])
                      for oid in ex["history_inputs"]]
        return [*references, current]

    def evidence(self, case, ex):
        return super().evidence(case, ex) + [
            dict(id=o["role"], path=o["path"]) for o in case["observations"]
            if "history" in o["role"] or "reference" in o["role"] or "demonstration" in o["role"]]


class Memory(Context):
    """The current state with or without the episode's history images."""
    role = "current_input"
    withheld, provided = "no-history", "history"
    context_image = "historical image"
    contrast = ("history", "no-history", "history_gain")


class ICL(Context):
    """A query image with or without before/after demonstrations of the action."""
    role = "query_input"
    withheld, provided = "no-demo", "demo"
    context_image = "reference image"
    labels = {**Task.labels, "demonstration_before_input": "reference image 1, before the demonstrated operation",
              "demonstration_after_input": "reference image 2, after the demonstrated operation"}

    def anchor(self, case, ex):
        return case["state_observations"][0]

    def reports_last_step(self, steps):
        return len(steps) > 1


TASKS = {"single": Single(), "multiview": Multiview(), "chain": Chain(), "memory": Memory(), "icl": ICL()}
