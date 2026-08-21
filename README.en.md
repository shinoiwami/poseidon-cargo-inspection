# poseidon-cargo-inspection

*[日本語](README.md)*

Prototype implementation for POSEIDON Concept, 1Q execution (Option A: Cargo
Inspection AI).

Integrates container X-ray images, CCTV footage, and sensor data with
multimodal AI to detect contraband, smuggling candidates, and tampering. See
the POSEIDON concept draft for details.

## License

The code in this repository is licensed under **AGPL-3.0** ([LICENSE](LICENSE)).
The fine-tuned model was trained on the CLCXray dataset, which is licensed for
**academic purposes only**, so the weights themselves **cannot be used or
redistributed outside research/academic purposes**. See [NOTICE.md](NOTICE.md)
for the license details of each dependency/model/dataset.

## What's not in this repo, and how to reproduce it yourself

The following, derived from CLCXray (an academic-purposes-only license), is
not included in this repository (never committed, in current or past commits):

- The CLCXray images and annotations themselves (`xray_train/`, `xray_samples/`)
- Model weights fine-tuned on CLCXray (`xray_train_runs/**/*.pt`, `*.pth`;
  only training statistics, configs, and logs are included)

The setup below still works without these, but in that case the generic
pretrained models (e.g. YOLO26s, auto-downloaded on first run) are used as-is,
and you won't reproduce the X-ray-specific detection accuracy documented in
[docs/model_comparison.md](docs/model_comparison.md).

To reproduce the CLCXray fine-tuning:

1. Obtain the images and annotations from the
   [official CLCXray repo](https://github.com/GreysonPhoenix/CLCXray) (requires
   agreeing to its academic-purposes-only license). See
   [docs/data_sources.md](docs/data_sources.md) for the exact source and
   provenance we actually used.
2. Fine-tune each backend with `scripts/finetune_yolo.py` /
   `scripts/finetune_rfdetr.py` / `scripts/finetune_faster_rcnn.py`.
3. The resulting weights inherit CLCXray's license and remain restricted to
   research/academic purposes (see [NOTICE.md](NOTICE.md)) — they cannot be
   redistributed.

## Current status (minimal functionality)

A minimal pipeline that inspects a locally placed sample image, identifies
objects in it, and writes the inspection result to a JSON file. Object
detection supports swappable backends; the default is
[RF-DETR](https://github.com/roboflow/rf-detr) Nano, with
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (YOLO26 series)
selectable via `--backend yolo` for comparison. See
[docs/model_selection.md](docs/model_selection.md) for the selection rationale
and [docs/model_comparison.md](docs/model_comparison.md) for measured
comparisons. It has been fine-tuned on CLCXray data, but those weights
themselves are not included in this repository (see "What's not in this repo"
above).

There are two configuration points worth knowing about, both updatable by
editing YAML files under `config/` without touching code.

- `config/annotations.yaml`: maps raw detector class names to display
  labels/categories. Edit this to change how classes are named or grouped on
  the ground. Classes with no entry here fall back to using the raw class name
  as the label (`category: unclassified`).
- `config/stop_list.yaml`: the list of labels/categories that should be
  flagged as "needs review". `stop_labels` must match `label` values in
  `annotations.yaml`, and `stop_categories` must match `category` values. Raw
  class names absent from `annotations.yaml` can also be listed here directly
  and will still be matched as-is.

### Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On first run, the pretrained weights for the model in use (about 350MB for
the default RF-DETR Nano, about 20MB for YOLO26s) are downloaded automatically
from the internet.

### Running

Place the image you want to inspect in `samples/` and run:

```
python -m cargo_inspection samples/test1.jpg
```

By default the result is written to `outputs/test1.json` (change with
`--output`). The console prints `[Needs Review]` or `[No Issues]`.

```
python -m cargo_inspection samples/test1.jpg --output outputs/result.json

# switch backend (default is rfdetr / nano)
python -m cargo_inspection samples/test1.jpg --backend yolo --model yolo26s.pt
python -m cargo_inspection samples/test1.jpg --backend rfdetr --model small
```

### Tests

Unit tests are provided that check only the annotation-labeling and
stop-list-matching logic, without exercising the detection model
(ultralytics/torch).

```
pip install -r requirements-dev.txt
pytest
```
