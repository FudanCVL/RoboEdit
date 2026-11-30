# RoboEdit: Benchmarking Visual Goal Editing for Embodied Manipulation

Kaining Ying<sup>*</sup>, Zhiquan Wu<sup>*</sup>, Guanglu Wan, Jie Hu, Henghui Ding<sup>✉</sup><br>
*Fudan University, Meituan*<br>
<sup>*</sup>Equal contribution

[![Project Page](https://img.shields.io/badge/Project-Page-514579?logo=googlechrome&logoColor=white)](https://fudancvl.github.io/robotics/roboedit/)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?logo=adobeacrobatreader&logoColor=white)](RoboEdit.pdf)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-ffd21e)](https://huggingface.co/datasets/FudanCVL/RoboEdit)

![RoboEdit](assets/teaser.png)

> **TL;DR:** A benchmark of 1,757 real-world robot, human and simulated manipulation cases in which an image editing model must turn the current camera view into the goal state an instruction asks for, over five settings: Single-Step, Multi-Step, Visual Memory, Multi-View and In-Context Learning.

## Release

- [x] Paper ([RoboEdit.pdf](RoboEdit.pdf))
- [x] Generation and evaluation code, with backends for six open editing models (Apache-2.0)
- [ ] [RoboEdit dataset](https://huggingface.co/datasets/FudanCVL/RoboEdit) (cases, frames and judge criteria), under CC BY-NC-SA 4.0

## Installation

```bash
git clone https://github.com/FudanCVL/RoboEdit.git
cd RoboEdit
pip install -e .              # evaluation only
pip install -e ".[models]"    # plus the open model backends
```

Download the dataset (3.7 GB):

```bash
huggingface-cli download FudanCVL/RoboEdit --repo-type dataset --local-dir data/RoboEdit
```

## Quick Start

The judge is any OpenAI-compatible endpoint; the paper uses GPT-6.1-sol. [demo.py](demo.py) edits one case with Qwen-Image-Edit-2511, judges the output and prints its score:

```bash
export OPENAI_API_KEY=...     # and OPENAI_BASE_URL for another endpoint
python demo.py --data data/RoboEdit --case candidate-scout-0040 --model qwen-image-edit
```

It prints the prompt the model received and writes the output, the judgment and `scores.json` to `runs/demo/qwen-image-edit/`. Every model receives the same prompt: the input images by name, one editing paragraph and the case instruction (`roboedit/generate.py`).

To benchmark your own model, write a class with `name`, `max_input_images` (`None` for no limit) and

```python
def edit(self, prompt, images, current, seed) -> PIL.Image:
    # images: the RGB inputs in prompt order; images[current] is the image to edit.
    # Return the edited image at the native canvas closest to images[current], without stretching or cropping.
```

and register it in [roboedit/models/\_\_init\_\_.py](roboedit/models/__init__.py).

## Evaluation

Generate every applicable output, then judge it three times as in the paper:

```bash
python scripts/generate.py --model qwen-image-edit --data data/RoboEdit --out runs/qwen-image-edit
python scripts/evaluate.py --data data/RoboEdit --run runs/qwen-image-edit --samples 3
```

Both commands continue where an earlier run stopped. The judge rates goal achievement (G) and four fidelity dimensions (object identity, embodiment integrity, physical plausibility, scene preservation) from 1 to 5; Multi-View adds cross-view compatibility (C). A case scores the product of its normalized goal rating, the mean of its fidelity ratings and, in Multi-View, its compatibility rating, and per-task scores on a 0 to 100 scale are written to `runs/<model>/scores.json`. With these settings Qwen-Image-Edit-2511 scores 36.7 on Single-Step and 16.2 on average over the five settings, as in Table 1 of the paper. The data format is in [docs/DATA.md](docs/DATA.md).

| `--model` | Model | Max input images |
|---|---|---|
| `qwen-image-edit` | Qwen-Image-Edit-2511 | no limit |
| `qwen-image-2.1` | Qwen-Image-2.1 | 10 |
| `flux-2-dev` | FLUX.2-dev | no limit |
| `flux-3-image-klein` | FLUX.3 Image Klein | 10 |
| `longcat-image-edit` | LongCat-Image-Edit | 1 |
| `step1x-edit` | Step1X-Edit v1.2 | 1 |
| `identity` | returns the input image (control) | no limit |

Experiments that need more input images than a model takes are skipped; pass the same limit to `scripts/evaluate.py --max-input-images`. In the paper, such experiments are run with the extra inputs packed into image grids, which this release does not include.

## License

The code is released under the [Apache-2.0 License](LICENSE). The RoboEdit dataset is licensed under a [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) License and is released for non-commercial research purposes only.

## Citation

```bibtex
@article{ying2026roboedit,
  title   = {RoboEdit: Benchmarking Visual Goal Editing for Embodied Manipulation},
  author  = {Ying, Kaining and Wu, Zhiquan and Wan, Guanglu and Hu, Jie and Ding, Henghui},
  journal = {arXiv preprint},
  year    = {2026}
}
```
