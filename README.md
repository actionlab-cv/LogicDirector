# LogicDirector: Enforcing Temporal Composition in Text-to-Video Generation

This repository is the official PyTorch implementation of our paper:

[LogicDirector: Enforcing Temporal Composition in Text-to-Video Generation](https://yujiangpu20.github.io/logicdirector/).

Yujiang Pu, Zixu Cheng, Shaogang Gong, Handong Zhao, and Yu Kong.

## Method Overview

![Overview of the LogicDirector framework](logicdirector/assets/framework.png)

<p align="justify"><em>Figure 1. An overview of the LogicDirector framework. It decomposes a text prompt into entities, actions, and relations, formulates them as first-order logic constraints, and evaluates using spatiotemporal cross-attention evidence during denoising. A gradient-free Best-of-n latent search then selects the most logically consistent candidate to steer sampling toward temporally compliant videos.</em></p>

## Installation

We use Python 3.10.19, PyTorch 2.9.0 and CUDA 12.8 on Linux. From the repository root, set up the environment for both inference and evaluation:

```bash
conda env create -f environment.yml
conda activate logicdirector
```

If you already have a Python 3.10+ environment with PyTorch installed for your CUDA version, you can install LogicDirector with:

```bash
pip install -e '.[generation,evaluation,parsing]'
```

[environment.yml](environment.yml) contains the package versions we tested; [pyproject.toml](pyproject.toml) defines the dependencies for pip installation. Model weights are downloaded from Hugging Face when first used.

## Inference

We support [CogVideoX-2B](https://huggingface.co/THUDM/CogVideoX-2b) and [Wan2.1-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers). We recommend Wan for better generation quality.

To try LogicDirector, run the frog example with either backbone. Its seed and parsed propositions are included, so no API key is needed.

**Wan2.1-1.3B**

```bash
CUDA_VISIBLE_DEVICES=0 python generate.py \
  --backbone wan \
  --sample-id 0043 \
  --set logic.entity_threshold=0.02 \
  --set search.proposal_seed=20260115 \
  --set vae_slicing=false \
  --set vae_tiling=false \
  --output outputs/wan-guided
```

**CogVideoX-2B**

```bash
CUDA_VISIBLE_DEVICES=0 python generate.py \
  --backbone cogvideox \
  --sample-id 0043 \
  --output outputs/cogvideox-guided
```

Add `--dry-run` to check the inputs and settings without loading the model. For a vanilla comparison with the same seed, add `--mode vanilla` and use a different output directory.

Videos and their generation settings are saved in the output directory. Use a different directory when comparing settings, or `--overwrite` to replace an existing run.

You can select another example by ID, or run all 200 TempBench prompts. These commands use Wan; change `--backbone wan` to `--backbone cogvideox` to run them with CogVideoX:

```bash
CUDA_VISIBLE_DEVICES=0 python generate.py \
  --backbone wan \
  --sample-id 0109 --output outputs/until
CUDA_VISIBLE_DEVICES=0 python generate.py \
  --backbone wan \
  --input logicdirector/data/tempbench.json --output outputs/tempbench
```

All prompts, propositions and evaluation annotations are in [TempBench](logicdirector/data/tempbench.json). Use `--sample-id ID` for a single prompt, `--relation before/after/then/until` for one relation, or `--limit N` for a smaller run.

Backbone settings are in [cogvideox.yaml](logicdirector/configs/cogvideox.yaml) and [wan.yaml](logicdirector/configs/wan.yaml). You can edit these files, pass your own YAML file with `--config PATH.yaml`, or change individual settings with `--set`:

```bash
CUDA_VISIBLE_DEVICES=0 python generate.py --sample-id 0043 --seed 42 \
  --set logic.w_temp=0.02 \
  --set logic.after_gap=3 \
  --set logic.temporal_topk_ratio=0.1 \
  --set search.num_proposals=2 \
  --set search.end_step=10 \
  --output outputs/custom
```

Results may differ across GPUs and library versions, even with the same seed.

## Custom prompts

For your own prompts, provide `prompt`, `seed` and `propositions` in a JSON file, following the format in TempBench:

```bash
python generate.py --input my_prompt.json --output outputs/custom-prompt
```

Use one temporal relation per prompt, and make sure the proposition labels appear in the text. For AFTER(p, q), p happens after q. If you only need vanilla generation, pass the text directly with `--mode vanilla --prompt TEXT`.

You can also use our [prompt parser](logicdirector/parsing.py) to create the JSON file. Set `OPENAI_API_KEY` before running:

```bash
python -m logicdirector.parsing --prompt 'A balloon inflates until it pops.' --output balloon.json
python generate.py --input balloon.json --output outputs/balloon
```

## Evaluation

We use [Qwen3-VL-32B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-32B-Thinking) for evaluation. It runs in the same Conda environment, but needs enough GPU memory to load the 32B model. First evaluate the generated videos, then calculate the scores:

```bash
CUDA_VISIBLE_DEVICES=0 python -m logicdirector.evaluation.evaluate \
  --video-dir outputs/tempbench --output results/tempbench.json
python -m logicdirector.evaluation.metrics results/tempbench.json \
  --output results/tempbench-metrics.json
```

For a smaller run, pass the same `--relation`, `--sample-id` or `--limit` to both commands. They use the included TempBench annotations by default; use `--annotations PATH` for your own data. The evaluation prompts and relation rules are in [protocol.json](logicdirector/evaluation/protocol.json), and can be replaced with `--protocol PATH`.

Use `--resume` to continue an interrupted run or retry failed videos. See `--help` for model and video sampling options.

The report gives entity existence (`S_ent`), event existence (`S_evt`) and temporal composition (`S_abs`, called `S_rel` in the paper). Missing videos and evaluation errors are also reported. By default, all selected videos must be scored; add `--allow-partial` if you want a report for an incomplete run.

Released under the [MIT License](LICENSE).
