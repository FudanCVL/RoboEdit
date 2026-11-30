# Data Format

RoboEdit has 1,757 cases. Each case is one JSON file in `cases/`, its judge criteria are in `criteria/` under the same
name, and its frames are in `frames/<case id>/`. All paths are relative to the dataset root.

```
RoboEdit/
├── cases/<id>.json       task, instructions and observations
├── criteria/<id>.json    expected result of every judged step (used only by the judge)
└── frames/<id>/NN.jpg    observations (some sources are PNG)
```

| Task | `direction` | Cases | Experiments |
|---|---|---:|---|
| Single-Step | `single` | 542 | `edit` |
| Multi-Step | `chain` | 301 | `turn1` ... `turnN`, each turn edits the model's own previous output |
| Visual Memory | `memory` | 301 | `history/turnN` and the control `no-history/turnN` |
| Multi-View | `multiview` | 312 | `view0` ... `viewN`, every view receives all views as input |
| In-Context Learning | `icl` | 301 | `demo/turnN` and the control `no-demo/turnN` |

The paper reports the `history` and `demo` conditions; the `no-history` and `no-demo` controls give the context gain.
Over all cases there are 3,772 outputs to generate.

## Cases

```json
{
  "id": "candidate-scout-0040",
  "direction": "single",
  "rounds": 1,
  "episode": 7,
  "source_category": "real",
  "robot_type": "galaxea_r1_v2_1",
  "action_category": "Pour / Scoop (Fluid & Granular)",
  "instructions": ["Tilt the small black pan with the right gripper and pour ..."],
  "instructions_zh": ["用右夹爪倾斜黑色小锅 ..."],
  "observations": [
    {"id": "obs-00", "role": "query_input", "view": "observation.images.head", "path": "frames/candidate-scout-0040/00.jpg"},
    {"id": "obs-01", "role": "recorded_target", "view": "observation.images.head", "path": "frames/candidate-scout-0040/01.jpg"}
  ]
}
```

- `instructions` holds one English instruction per step (`instructions_zh` is the Chinese version, not used by the
  code). Multi-Step cases have one instruction per turn. A Multi-View case has one instruction per camera in the
  order of `instruction_views`, or one shared instruction when that field is absent.
- `rounds` is the number of edits a case asks for in sequence.
- `source_category` is `real` (real robots), `simulation` or `human` (human hands); `robot_type` names the embodiment
  and `action_category` the kind of operation. `task_variant` is set for In-Context Learning cases.
- `observations[*].role` tells what a frame is:
  - inputs: `query_input`, `current_input` (Visual Memory), `initial_input` (Multi-Step), `history_N_input`,
    `reference_N_input`, `demonstration_before_input` and `demonstration_after_input`;
  - targets: `recorded_target` and `step_N_recorded_target`, the recorded frame after the instruction was carried
    out. Targets are never given to the model; the judge sees them as one valid outcome.
- `view` is the camera of the frame.

`roboedit.data.load_cases` reads the cases and splits each into its experiments (`roboedit/tasks.py`), with the
inputs, the image to edit and the instruction of each.

## Criteria

```json
{"id": "candidate-scout-0040", "steps": {"output": {"solution_en": "Tilt the small black pan with the right gripper and pour ..."}}}
```

Each judged step has one human-verified `solution_en`, the expected goal state. Steps are `output` for single-edit
cases, `turnN` for Multi-Step and multi-round cases and `viewN` for Multi-View. The judge rates the goal (G) against
it; the four quality dimensions (I, E, P, S) use the same criteria in every case (`roboedit/data.py`). Multi-View
outputs are rated per view on I, E, P and S, and jointly on the goal and cross-view compatibility (C).

## Runs

A run is one model's results, written by `scripts/generate.py` and `scripts/evaluate.py`:

```
runs/<model>/
├── output/<case>/<experiment>.png       the generated image; its generation record (inputs, prompt, seed,
│                                        sizes, time) is in the PNG text chunk "roboedit"
├── judgments/<case>/<experiment>.json   judge ratings; sample k > 0 is <experiment>@k.json
└── scores.json                          per case and per task scores
```

An output or judgment is done once its file exists, so a rerun continues where the last one stopped. A judgment that
could not be parsed leaves `<experiment>.failed`; delete it to judge again.
