# RoboEdit

RoboEdit is a benchmark of goal-conditioned image editing for robot manipulation. Given one or more real robot
camera images and an instruction, a model edits the current image to show the scene right after the instruction is
carried out. A judge model rates each output against human-verified criteria.

The benchmark has five tasks:

| Task | `direction` | What the model gets |
|---|---|---|
| Single-Step | `single` | one real image |
| Multi-Step | `chain` | its own previous outputs plus the original image, turn by turn |
| Multi-View | `multiview` | every synchronized camera view; it edits each view in turn |
| Visual Memory | `memory` | the current image, with (`history`) and without (`no-history`) earlier history images |
| In-Context | `icl` | a query image, with (`demo`) and without (`no-demo`) a before/after demonstration |

## 1. Install

```bash
pip install -r requirements.txt
```

Python 3.10 or newer. `torch` and `diffusers` are only needed for the Qwen-Image-Edit example backend.

## 2. Data

The dataset is not part of this repository (download location to be announced). Put it at `data/RoboEdit/`:

```
data/RoboEdit/
  cases/<case_id>.json      # one case per file
  criteria/<case_id>.json   # judge-only solutions; never shown to the editing model
  frames/<case_id>/NN.jpg   # the selected real frames
```

A case file:

```json
{
  "id": "candidate-scout-0176",
  "direction": "memory",
  "rounds": 1,
  "instructions": ["Compare the historical and current images to identify ..."],
  "observations": [
    {"id": "obs-00", "role": "history_input",   "view": "observation.images.head", "path": "frames/candidate-scout-0176/00.jpg"},
    {"id": "obs-01", "role": "current_input",   "view": "observation.images.head", "path": "frames/candidate-scout-0176/01.jpg"},
    {"id": "obs-02", "role": "recorded_target", "view": "observation.images.head", "path": "frames/candidate-scout-0176/02.jpg"}
  ]
}
```

- `instructions` has one instruction per round (Multi-Step and some Memory/ICL cases have several rounds; Multi-View
  has one per view, ordered by `instruction_views`).
- Observation roles: `query_input` (Single, Multi-View, ICL), `initial_input` (Multi-Step), `current_input` (Memory),
  `history_input` / `history_<n>_input` (Memory), `reference_input` / `reference_<n>_input` or
  `demonstration_before_input` / `demonstration_after_input` (ICL), and
  `recorded_target` (or `step_<n>_recorded_target` for several rounds). Recorded targets are real frames of one valid
  outcome; only the judge sees them.
- A criteria file holds, per step (`output`, `turn<n>` or `view<n>`), the expected result as `solution_en`.

## 3. Generate

```bash
python -m roboedit.generate --model qwen-image-edit --data data/RoboEdit --out runs/qwen-image-edit
```

`--cases ID ...` limits a run to some cases; `--model identity` returns the input unchanged (no GPU) and is a quick
end-to-end check. Outputs go to `runs/<model>/output/<case>/<experiment>.png`, each with its generation record
(inputs, prompt, seed, sizes) in the PNG text chunk `roboedit`. Existing outputs are skipped, so a rerun resumes.

Every model gets the same prompt (`roboedit/generate.py: generation_prompt`): the input images by name, one editing
paragraph and the case instruction. Multi-Step chains are self chains: each turn edits the model's own previous
output, never a recorded target. Seed 42.

### Adding a model

Write a class with `name`, `max_input_images` (`None` = unlimited) and `edit(prompt, images, current, seed)`
returning a PIL image, and register it in `roboedit/models/__init__.py`. `images` are the RGB inputs in prompt order
and `images[current]` is the image to edit. Return the edit at the model's native canvas closest to `images[current]`,
keeping its aspect ratio; do not stretch or crop. Experiments needing more images than `max_input_images` are left
out. See `roboedit/models/qwen_image_edit.py`.

## 4. Evaluate

```bash
export OPENAI_API_KEY=...        # OPENAI_BASE_URL for any other OpenAI-compatible endpoint
python -m roboedit.evaluate --data data/RoboEdit --model qwen-image-edit --run runs/qwen-image-edit \
    --judge-model gpt-6.1-sol --reasoning-effort medium --workers 8
```

The judge (prompt: `roboedit/judge_prompt.md`) sees the candidate, the images the editing model received, the real
identity anchor, the recorded target and, for Memory/ICL, the context images. It rates the goal `G` and four quality
dimensions (identity `I`, embodiment `E`, physics `P`, scene `S`) on 1-5 and answers the goal fact, as strict JSON.
Judgments go to `runs/<model>/judgments/`; an answer that is cut off or not valid JSON leaves a `.failed` file (delete
it to retry). `--samples N` judges each request N times (seeds 42, 43, ...) and averages; `--workers 0` only
aggregates.

Scoring (`roboedit/tasks.py`): ratings map to 0-1 as `(r - 1) / 4`; a step scores `100 * G * mean(I, E, P, S)`; a
Multi-Step or two-round run is the mean of its steps; a Multi-View case is
`100 * G_joint * mean(C1, C2) * mean(per-view quality)`, with a joint judgment of cross-view consistency.
`runs/<model>/scores.json` holds per-run, per-case and per-task scores (`summary[].score_0_100`, set once every case of
a task is judged), dimension means, Multi-Step turn curves and the history gain of Visual Memory.

## Layout

```
roboedit/
  tasks.py          the five tasks: experiments, inputs, judge requests, scoring
  data.py           dataset loading, criteria, run directory
  generate.py       generation prompt and loop
  judge.py          judge requests and call, aggregation
  evaluate.py       judging and scores.json
  judge_prompt.md   the judge's system prompt
  models/           model backends (identity, qwen_image_edit)
```
