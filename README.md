# LogicDirector: Enforcing Temporal Composition in Text-to-Video Generation

This repository is the official PyTorch implementation of our paper:

[LogicDirector: Enforcing Temporal Composition in Text-to-Video Generation](https://yujiangpu20.github.io/logicdirector/).

Yujiang Pu, Zixu Cheng, Shaogang Gong, Handong Zhao, and Yu Kong.

## Method Overview

![Overview of the LogicDirector framework](logicdirector/assets/framework.png)

<p align="center"><em>Figure 1. An overview of the LogicDirector framework. It decomposes a text prompt into entities, actions, and relations, formulates them as first-order logic constraints, and evaluates using spatiotemporal cross-attention evidence during denoising. A gradient-free Best-of-n latent search then selects the most logically consistent candidate to steer sampling toward temporally compliant videos.</em></p>

## Installation

Create the tested Linux/NVIDIA environment from the repository root. It includes inference, evaluation and optional prompt parsing dependencies (Python 3.10.19, PyTorch 2.9.0, CUDA 12.8):

```bash
conda env create -f environment.yml
conda activate logicdirector
```

For an existing Python 3.10+ environment, install PyTorch for your CUDA platform first, then install the required components:

```bash
pip install -e '.[generation,evaluation,parsing]'
```

Dependencies are declared in `pyproject.toml`; `environment.yml` records tested package versions. Checkpoints are downloaded from Hugging Face on first use. Choose a GPU with sufficient memory for the model and video size; the default Qwen3-VL-32B-Thinking evaluator requires suitable GPU memory.

## Inference

**[Wan2.1-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) is the default backbone**; [CogVideoX-2B](https://huggingface.co/THUDM/CogVideoX-2b) is also supported.

The included frog example contains propositions and a seed, so no parser API is needed:

```bash
CUDA_VISIBLE_DEVICES=0 python generate.py \
  --sample-id 0043 \
  --set logic.entity_threshold=0.02 \
  --set search.proposal_seed=20260115 \
  --set vae_slicing=false \
  --set vae_tiling=false \
  --output outputs/wan-guided
```

Append `--dry-run` to check the command without loading checkpoints. For a matched vanilla comparison, add `--mode vanilla` and change the output to `outputs/wan-vanilla`.

Each output directory contains an MP4 and a JSON with the input, configuration, seed and run metadata. To use CogVideoX, add `--backbone cogvideox`.

Run the additional examples or the 200-prompt TempBench set:

```bash
CUDA_VISIBLE_DEVICES=0 python generate.py \
  --sample-id 0109 --output outputs/until
CUDA_VISIBLE_DEVICES=0 python generate.py \
  --input logicdirector/data/tempbench.json --output outputs/tempbench
```

`logicdirector/data/tempbench.json` contains all 200 prompts, propositions and evaluation annotations. Select a relation with `--relation before/after/then/until`, a sample with `--sample-id ID`, or a bounded run with `--limit N`. Example IDs are 0043 (BEFORE), 0088 (AFTER), 0109 (UNTIL) and 0185 (THEN). Choose an input or selection explicitly. Use a separate output directory for different settings; `--overwrite` explicitly replaces existing outputs.

The complete default configuration is in `logicdirector/configs/wan.yaml`; `logicdirector/configs/cogvideox.yaml` contains only CogVideoX overrides. Custom YAML configs override the defaults, including individual nested fields. Inspect resolved settings with `--dry-run`, supply your own overrides with `--config PATH.yaml`, or set individual fields:

```bash
CUDA_VISIBLE_DEVICES=0 python generate.py --sample-id 0043 --seed 42 \
  --set logic.w_temp=0.02 \
  --set logic.after_gap=3 \
  --set logic.temporal_topk_ratio=0.1 \
  --set search.num_proposals=2 \
  --set search.end_step=10 \
  --output outputs/custom
```

Seeds support matched guided/vanilla runs; results can vary across devices and library versions.

## Custom prompts

Custom JSON inputs use the same `prompt`, `seed` and `propositions` structure as entries in TempBench. Evaluation annotations are only needed for evaluation.

```bash
python generate.py --input my_prompt.json --output outputs/custom-prompt
```

One binary temporal relation is supported per prompt. AFTER(p, q) means p occurs after q. Proposition labels must occur in the prompt. A new vanilla prompt can be supplied directly with `--mode vanilla --prompt TEXT`.

Optional API parsing requires `OPENAI_API_KEY` in the environment:

```bash
python -m logicdirector.parsing --prompt 'A balloon inflates until it pops.' --output balloon.json
python generate.py --input balloon.json --output outputs/balloon
```

## Evaluation

Read generated videos, save per-video judgments, and aggregate scores:

```bash
CUDA_VISIBLE_DEVICES=0 python -m logicdirector.evaluation.evaluate \
  --video-dir outputs/tempbench --output results/tempbench.json
python -m logicdirector.evaluation.metrics results/tempbench.json \
  --output results/tempbench-metrics.json
```

Evaluation and metrics use the same bundled TempBench file. Pass the same `--relation`, `--sample-id` or `--limit` to both commands for a smaller run; no split file is needed. Use `--annotations PATH` for custom data. Evaluation templates and relation rules are in `logicdirector/evaluation/protocol.json`; choose a custom file with `--protocol PATH`.

Use `--resume` to retry interrupted or failed evaluation. Model, device, video sampling and decoding settings are configurable through `--help`.

Scores include entity existence (`S_ent`), event existence (`S_evt`) and successful temporal composition (`S_abs`, corresponding to the paper's `S_rel`). Coverage and query errors are reported. Aggregation rejects missing or failed samples unless `--allow-partial` is explicitly supplied.

Released under the [MIT License](LICENSE).
