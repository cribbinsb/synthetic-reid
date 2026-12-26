# synthetic-reid

**Synthetic person ReID image generation toolkit for identity-consistent surveillance-style collages.**

This repository generates `1024x1024` person ReID collage images (default `4x4`) where each panel preserves identity while varying viewpoint, pose, lighting, occlusion, and scene context.

**Dataset:** [MERQA-bench/synthetic-reid on Hugging Face](https://huggingface.co/datasets/MERQA-bench/synthetic-reid)

## Why synthetic-reid

Many commonly used ReID datasets are excellent for crop-only matching benchmarks, but are less aligned with single-pass detector + ReID model training. This project is designed to address that gap:

- Existing ReID datasets are often built from tight person crops, which is useful for standalone ReID but not ideal when ReID is trained as a branch inside a single-pass detector.
- Background diversity is frequently limited, which can encourage shortcut learning (matching context/background cues instead of identity-specific features).
- Camera-view variation is often narrow, making it harder to generalize across real CCTV-style angle changes.
- Licensing and usage rights are sometimes restrictive or unclear for production deployment, so this project emphasizes clearer usage terms.

## Contents

- [Why synthetic-reid](#why-synthetic-reid)
- [Example outputs](#example-outputs)
- [The synthetic-reid dataset](#the-synthetic-reid-dataset)
- [What this toolkit does](#what-this-toolkit-does)
- [Quickstart](#quickstart)
- [Key CLI options](#key-cli-options)
- [Output layout](#output-layout)
- [License](#license)

---

## Example outputs

| Example | Example |
|---|---|
| <img src="images/image-20260407T130648Z-2034.jpg" width="420" alt="Synthetic ReID example 1"> | <img src="images/image-20260407T130648Z-2051.jpg" width="420" alt="Synthetic ReID example 2"> |

---

## The synthetic-reid dataset

**[Download it from Hugging Face](https://huggingface.co/datasets/MERQA-bench/synthetic-reid)**

A ready-made dataset, generated with this toolkit:

- `3035` collage images, each showing one made-up person
- About `48500` views of people in total (from `4x4` grids)

It's licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

---

## What this toolkit does

- Generates identity-consistent ReID collages at `1:1` aspect ratio
- Enforces per-panel variation across camera angle, orientation, pose, lighting, occlusion, and background
- Includes strict no-text constraints (no overlays, logos, labels, or readable text)
- Supports both synchronous generation and asynchronous batch workflows

Shared generation logic for prompting, identity sampling, decoding, and cost estimation lives in `reid_common.py`.

---

## Quickstart

```bash
cd synthetic-reid
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="YOUR_API_KEY"
```

### Standard mode (fast iteration)

```bash
python generate_reid_dataset.py --num-images 1
```

```bash
python generate_reid_dataset.py \
  --num-images 1 \
  --subgrid 4x4 \
  --person "middle-aged black man" \
  --must-include-scenarios "a supermarket aisle" "a park at night with street lamps"
```

```bash
python generate_reid_dataset.py \
  --num-images 1 \
  --subgrid 2x4 \
  --person "middle-aged black man" \
  --with-item "with an umbrella"
```

```bash
python generate_reid_dataset.py --num-images 200 --subgrid 2x4
```

```bash
python generate_reid_dataset.py --num-images 3 --dry-run
```

### Batch mode (high-volume, lower unit cost)

```bash
python generate_reid_dataset_batch.py --num-images 200 --subgrid 2x4
```

```bash
python generate_reid_dataset_batch.py --num-images 200 --prepare-only
```

---

## Key CLI options

`generate_reid_dataset.py`:
- `--num-images` number of collages to generate
- `--subgrid` grid layout (`4x4`, `2x4`, etc.)
- `--model` model id (default `gemini-3.1-flash-image-preview`)
- `--output-dir` output root directory
- `--seed` deterministic random seed
- `--person` fixed identity description
- `--with-item` fixed accessory/action constraint
- `--must-include-scenarios` required scenario prompts
- `--dry-run` prompt generation only

`generate_reid_dataset_batch.py`:
- includes relevant options above
- `--poll-seconds` batch polling interval
- `--prepare-only` emit JSONL and stop

---

## Output layout

Standard run:
- `outputs/run-<timestamp>/`
- image files (`.png`/`.jpg`)
- `summary.json`

Batch run:
- `outputs/batch-run-<timestamp>/`
- `batch-input.jsonl`
- `batch-output.jsonl` (when complete)
- image files (`.png`/`.jpg`)
- `summary.json`

---

## License

- **Code:** [GNU AGPL v3.0](LICENSE)
- **Dataset**, including the example images in `images/`: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), which means free to use with credit, but not commercially

Generated data from this toolkit is often used in downstream training workflows that include third-party datasets, models, and frameworks with their own license restrictions. You must review and comply with all applicable license terms before using generated data or derived models in any product or service. This is your responsibility; it is not waived by the licenses above.

Contact: [bernandocribbenza@gmail.com](mailto:bernandocribbenza@gmail.com?subject=synthetic-reid%20question)
