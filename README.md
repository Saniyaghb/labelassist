# LabelAssist

A **general-purpose** web app for labeling images with **boxes and polygon masks**: any kind of image
(e.g. street scenes, underwater photos, retail shelves, microscopy), **your own label set per project**, and AI
assistance that works for **new image types and new classes without training**. Annotations are exported as
**COCO or YOLO**, together with the images.

| AI feature | Model | What it saves |
|---|---|---|
| **Auto pre-label**: boxes + confidence for *your* labels | **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`, Hugging Face Transformers), an open-vocabulary detector prompted with the project's label names | drawing every box by hand |
| **Smart click**: click an object, get its mask | **Segment Anything** (SAM, `facebook/sam-vit-base`), class-agnostic, works on any object | tracing polygons by hand |
| *Optional* **custom model**: learns from labeled data | Faster R-CNN ResNet-50-FPN v2 (torchvision), fine-tuned on a COCO-format dataset with `scripts/finetune_detector.py` | further corrections in a hard domain (dense retail shelves: AP50 0.57 zero-shot → 0.82 fine-tuned) |

Nothing about the classes is hard-coded: labels are created by the user per project and are sent to the
detector as text. A label can also get a short plain-language **description for the AI** (e.g. label `RBC` →
"red blood cell"), which the detector reads instead of the label name.

All models are downloaded once and run **inside the backend process**. No hosted AI API is used. The UI, API,
database, export code, model integration (incl. the Grounding DINO post-processing) and evaluation are written for
this project; the models, libraries and datasets are listed under [References](#references).

## Links

| What | Link |
|---|---|
| Source code | https://github.com/Saniyaghb/labelassist |
| Fine-tuned custom model (Hugging Face) | https://huggingface.co/Saniya41/labelassist-shelf-fasterrcnn |
| Dataset annotated with LabelAssist (COCO + YOLO, with images) | https://huggingface.co/datasets/Saniya41/labelassist-underwater-coco |
| Project report and demo video | submitted on Moodle |

## Run (one command)

```bash
docker compose up --build            # CPU, works anywhere      -> open http://localhost:8000
# with an NVIDIA GPU (needs the NVIDIA Container Toolkit):
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Open **http://localhost:8000** in the browser (the log line `Uvicorn running on http://0.0.0.0:8000` means the
server listens on all addresses; `0.0.0.0` itself is not a browser address).

The first start downloads the model weights (~1.1 GB: SAM + Grounding DINO) into `./data/weights`; the top bar shows
`SAM: … · detector: grounding-dino-tiny` once they are loaded. On a laptop CPU the first pre-label after a start takes
about 40 s (model loading), later ones a few seconds. Everything (database, images, weights) lives in `./data`, which
is not part of the repository. To pre-download the weights: `docker compose run --rm app python scripts/download_weights.py`.

**Optional custom model:** download `detector_finetuned.pt` from the Hugging Face link above and put it at
`data/weights/detector_finetuned.pt`. Without it the app works normally and the "Custom model" option is disabled.

### Without Docker (e.g. a lab machine)

```bash
./run_local.sh                         # creates .venv, installs torch (CUDA 12.1 wheels) + requirements, starts the server
TORCH_INDEX=https://download.pytorch.org/whl/cpu ./run_local.sh   # no GPU
```

## Use

1. **Project**: pick one in the top bar or press **+ New** (each project has its own images, labels and export).
2. **Labels**: type your own label names on the left (keys `1`–`9` select a label). Optional: "describe it for
   the AI" (✎): the detector reads this text instead of the label name.
3. **Upload images** of any kind (JPG, PNG, BMP, WebP).
4. Choose a mode: **Assisted** (AI on) or **Manual** (AI buttons disabled, the baseline for measuring effort).
5. Label:
   * **Auto pre-label (N)** → dashed *proposed* boxes for your labels with scores. Detector: *Any label
     (open-vocabulary)* (default) or *Custom model* (only if the weights file is present). Adjust the confidence slider
     (≈0.3 for the open-vocabulary detector, ≈0.5 for the custom model); `A` accepts one, `Shift+A` accepts all;
     moving/resizing a proposal accepts it; `Del` removes false positives. To fix a wrong label, select the box and
     press the label's number key.
   * **Smart click (S)** → left-click on the object, right-click (or Shift+click) on what is *not* the object, `Enter`
     commits. Work on one object at a time; `Esc` cancels.
   * **Box (B)**, **Polygon (P)**, **Select (V)** for manual work and corrections. Wheel = zoom, Space+drag = pan, `F` = fit.
6. **Done & next (Enter)** writes time + action count of the image to the worklog (**Worklog CSV** button).
7. **Export COCO / YOLO** (zip with the project's images). Only *accepted* annotations are exported.

### Optional: train a custom model on your own labels

```bash
# export COCO from the app, unzip it to e.g. my_export/, then:
python scripts/finetune_detector.py --coco my_export/annotations.json --root my_export --epochs 12
# restart the server -> "Custom model" becomes selectable in the AI panel
```

The published model was trained this way on 300 SKU-110K shelf tiles (one class, `product`); see step 3 of the evaluation commands below.

## API

Interactive docs at `http://localhost:8000/docs`. Main routes: `GET/POST /api/projects`,
`POST /api/images?project_id=`, `GET/POST /api/classes`, `POST /api/images/{id}/segment` (clicks → polygon),
`POST /api/images/{id}/prelabel` (`{"detector": "open_vocab" | "custom"}`), `GET /api/export?project_id=&format=coco|yolo`,
`GET /api/worklog.csv`, `GET /api/stats`.

## Results

All result files are in `eval/results/`.

| What | Result |
|---|---|
| Zero-shot Auto pre-label, AP50 | street (COCO) 0.69 · retail shelves (SKU-110K) 0.57 · underwater (RF100 aquarium) 0.31 · blood cells (RF100 BCCD) 0.31 |
| Custom model on shelves, AP50 | 0.82 (COCO Faster R-CNN 0.33, zero-shot 0.57) |
| Smart click (SAM), mean IoU after 1 / 3 / 5 clicks | 0.65 / 0.82 / 0.85; 2.7 clicks to reach 85% IoU |
| Simulated effort saved, boxes | street 35% · shelves 28% (custom model 56%) · underwater −3% · blood cells −9% |
| Simulated effort saved, masks | 68% |
| Real assisted session in the app (4 underwater images) | 24 objects with 22 actions instead of 48 (54% fewer), 200 s |

## Reproduce the evaluation

See `docs/EVALUATION_PROTOCOL.md` for every command in order. Short version (inside the container or the venv,
from the repo root):

```bash
pip install -r eval/requirements.txt
# 1) zero-shot open-vocabulary detection on several image domains (the dataset's own label names are the prompt)
python eval/prepare_coco_subset.py --ann instances_val2017.json --images val2017 --classes person car bicycle traffic\ light dog --n 200 --study-n 0 --out data/eval/coco_street
python eval/prepare_hf_subset.py --hf-id Francesco/aquarium-qlnqy --n 100 --out data/eval/aquarium
python eval/prepare_hf_subset.py --hf-id Francesco/bccd-ouzjz --out data/eval/bccd
python eval/detector_map.py --coco data/eval/coco_street/annotations.json --images data/eval/coco_street/images --model open_vocab --tag coco_street
python eval/detector_map.py --coco data/eval/aquarium/annotations.json --images data/eval/aquarium/images --model open_vocab --tag aquarium
python eval/detector_map.py --coco data/eval/bccd/annotations.json --images data/eval/bccd/images --model open_vocab --tag bccd
python eval/detector_map.py --coco data/eval/bccd/annotations.json --images data/eval/bccd/images --model open_vocab --prompts eval/prompts_bccd.json --tag bccd_described
python eval/agnostic_ap.py --coco data/eval/aquarium/annotations.json --detections eval/results/detector_open_vocab_aquarium.json
# 2) SAM click quality
python eval/prepare_coco_subset.py --ann instances_val2017.json --images val2017 --classes bottle cup banana apple orange --n 200 --study-n 0 --out data/eval/coco_grocery
python eval/sam_clicks.py --coco data/eval/coco_grocery/annotations.json --images data/eval/coco_grocery/images
# 3) optional custom model in a hard domain (SKU-110K shelves, 3x3 tiles)
python eval/prepare_sku110k_subset.py --root SKU110K_fixed --split train --n 300 --grid 3 --out data/eval/sku_train
python eval/prepare_sku110k_subset.py --root SKU110K_fixed --split test --n 200 --study-n 60 --grid 3 --out data/eval/sku_test
python scripts/finetune_detector.py --coco data/eval/sku_train/annotations.json --root data/eval/sku_train --epochs 12
python eval/detector_map.py --coco data/eval/sku_test/annotations.json --images data/eval/sku_test/images --model pretrained --agnostic
python eval/detector_map.py --coco data/eval/sku_test/annotations.json --images data/eval/sku_test/images --model open_vocab --tag sku_test
python eval/detector_map.py --coco data/eval/sku_test/annotations.json --images data/eval/sku_test/images --model finetuned
# 4) effort: simulated annotator + real session in the app
python eval/effort_proxy.py --coco data/eval/aquarium/annotations.json --detections eval/results/detector_open_vocab_aquarium.json --tag aquarium
python eval/analyze_worklog.py --csv eval/results/worklog_underwater_scenes.csv
```

The datasets themselves are not in the repository (size and licences); the scripts download or convert them.

Useful environment variables: `LABELASSIST_OPEN_VOCAB_ID=IDEA-Research/grounding-dino-base` (more accurate, slower),
`LABELASSIST_SAM_ID=facebook/sam-vit-large`, `LABELASSIST_MAX_DETECTIONS=300`, `LABELASSIST_DEVICE=cpu`.

## Tests

`LABELASSIST_FAKE_MODELS=1 pytest -q` runs the API end-to-end with stub models (no GPU, no downloads).

## Layout

```
backend/app/        FastAPI app (main.py), SQLite (db.py), export (export.py),
                    models/ (open_vocab.py = Grounding DINO, segmenter.py = SAM, detector.py = custom Faster R-CNN, stubs)
frontend/           plain HTML/CSS/JS canvas UI, no build step (index.html, app.js, style.css)
scripts/            download_weights.py, finetune_detector.py
eval/               scripts that produce every number in the report; eval/results/ = their outputs
docs/               EVALUATION_PROTOCOL.md (exact evaluation commands)
tests/              API tests (pytest)
Dockerfile, docker-compose*.yml   one-command start (CPU / GPU)
data/               created at run time (weights cache, uploaded images, labelassist.db); not in git
```

## Known limitations

* Zero-shot quality depends on the domain: good on everyday and retail images, weak on look-alike classes
  (shark vs. stingray) and on cryptic label names (RBC, platelets). Then use manual boxes + Smart click, or train a
  custom model on your corrected labels.
* SAM polygons keep only the largest outer contour (holes / disconnected parts are dropped).
* Polygon vertices cannot be dragged; refine a mask with more clicks or redraw it. Box handles can be dragged.
* Single-user, no authentication; images are loaded from local disk.
* The custom model is one global model, trained offline with a script (labels are matched to a project's labels by name).

## References

**Models:** Grounding DINO (Liu et al., ECCV 2024; weights `IDEA-Research/grounding-dino-tiny`, Apache-2.0) ·
Segment Anything (Kirillov et al., ICCV 2023; weights `facebook/sam-vit-base`) · Faster R-CNN (Ren et al., NeurIPS 2015),
torchvision `fasterrcnn_resnet50_fpn_v2` with `COCO_V1` weights (Li et al., 2021).

**Datasets (evaluation and fine-tuning only, not redistributed):** COCO val2017 (Lin et al., ECCV 2014) ·
Roboflow-100 aquarium and BCCD (Ciaglia et al., 2022; Hugging Face `Francesco/aquarium-qlnqy`, `Francesco/bccd-ouzjz`) ·
SKU-110K (Goldman et al., CVPR 2019; academic, non-commercial use).

**Libraries:** PyTorch + torchvision, Hugging Face Transformers + datasets, FastAPI, Uvicorn, Pydantic, SQLite,
OpenCV, Pillow, NumPy, pycocotools, pandas, SciPy, Matplotlib, Docker. Click-simulation protocol for SAM:
Sofiiuk et al., ICIP 2022.
