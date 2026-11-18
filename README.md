# RoboEdit

A benchmark of goal-conditioned image editing for robot manipulation: given real robot camera images and an
instruction, a model edits the current image to show the scene right after the instruction is carried out.

Five tasks: **Single-Step**, **Multi-Step** (each turn edits the model's own previous output), **Multi-View**,
**Visual Memory** (with and without history images) and **In-Context** (with and without a demonstration).

## Install

```bash
pip install -r requirements.txt
```

## Data

Download location to be announced. Place it at `data/RoboEdit/`:

```
cases/<id>.json       direction (task), instructions, observations (id, role, view, path)
criteria/<id>.json    judge-only expected result per step
frames/<id>/*.jpg
```

## Generate

```bash
python -m roboedit.generate --model qwen-image-edit --data data/RoboEdit --out runs/qwen-image-edit
```

| `--model` | Max input images (- = no limit) |
|---|---|
| `qwen-image-edit` (Qwen-Image-Edit-2511) | - |
| `qwen-image-2.1` | 10 |
| `flux-2-dev` | - |
| `flux-3-image-klein` | 10 |
| `longcat-image-edit` | 1 |
| `step1x-edit` (v1.2) | 1 |
| `identity` (returns the input; pipeline check) | - |

Experiments needing more images than a model takes are skipped. To add a model, implement
`edit(prompt, images, current, seed) -> PIL.Image` and register it in `roboedit/models/__init__.py`.

## Evaluate

```bash
export OPENAI_API_KEY=...   # or OPENAI_BASE_URL for any OpenAI-compatible endpoint
python -m roboedit.evaluate --data data/RoboEdit --model qwen-image-edit --run runs/qwen-image-edit \
    --judge-model gpt-6.1-sol
```

The judge rates the goal (G) and four quality dimensions (identity, embodiment, physics, scene) from 1 to 5; a step
scores `100 * G * mean(quality)`, mapped to 0-1 first. Per-task scores are written to `runs/<model>/scores.json`.
