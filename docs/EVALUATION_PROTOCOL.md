# Evaluation protocol

The report needs (1) **model quality**, (2) **effort saved: manual vs assisted**, (3) **failure cases**.
Because the tool is general-purpose, the main question is: **does the AI still help on new image types and
new classes?** So the default pre-labeler (Grounding DINO) is evaluated **zero-shot on several different
domains**, using each dataset's own label names as the prompt, exactly as a user would type them.

## 1. Datasets (all small test subsets; the models were never trained on them)
| Domain | Source | Labels (= prompt) | Command |
|---|---|---|---|
| Street / everyday | COCO val2017 | person, car, bicycle, traffic light, dog | `prepare_coco_subset.py --classes person car bicycle "traffic light" dog --n 200 --study-n 0 --out data/eval/coco_street` |
| Underwater animals | Roboflow-100 `aquarium` (HF `Francesco/aquarium-qlnqy`) | fish, jellyfish, penguin, puffin, shark, starfish, stingray | `prepare_hf_subset.py --hf-id Francesco/aquarium-qlnqy --n 100 --study-n 30 --out data/eval/aquarium` |
| Microscopy (medical) | Roboflow-100 `bccd` (HF `Francesco/bccd-ouzjz`) | Platelets, RBC, WBC | `prepare_hf_subset.py --hf-id Francesco/bccd-ouzjz --n 100 --out data/eval/bccd` |
| Retail shelves (dense) | SKU-110K, 3×3 tiles | product | `prepare_sku110k_subset.py --grid 3 ...` (see README) |
| Masks (SAM) | COCO val2017 grocery | bottle, cup, banana, apple, orange | `prepare_coco_subset.py --classes bottle cup banana apple orange --n 200 --out data/eval/coco_grocery` |

If a Hugging Face id does not load, choose another detection dataset from https://huggingface.co/Francesco
(Roboflow-100 has 100 domains). Cite COCO (Lin et al., 2014), Roboflow-100 (Ciaglia et al., 2022) and
SKU-110K (Goldman et al., 2019).

## 2. Model quality
| What | Command | Report |
|---|---|---|
| Open-vocabulary detector, zero-shot, per domain | `eval/detector_map.py --model open_vocab --tag <domain>` | AP, AP50, AP75, AP50 per class – one row per domain |
| Effect of a plain-language description (bccd) | `--prompts eval/prompts_bccd.json --tag bccd_described` | AP50 with label names vs with descriptions ("RBC" → "red blood cell") |
| Custom model (learning loop) on the hardest domain | SKU: `--model pretrained --agnostic`, `scripts/finetune_detector.py`, `--model finetuned`; also `--model open_vocab --tag sku` | open-vocab zero-shot vs COCO detector vs fine-tuned |
| SAM click quality | `eval/sam_clicks.py` | mIoU@1…5, NoC@85, NoC@90, fail rate, by object size |
| Label quality of your own output | `eval/score_export.py` | precision/recall/F1@0.5, mean IoU of matched boxes |

Results already measured (22 Nov, datalab GPU): SKU tiles – COCO Faster R-CNN AP50 0.33 → fine-tuned 0.82;
SAM mIoU@1/3/5 = 0.65/0.82/0.85, NoC85 2.7.

## 3. Effort saved
**(a) Simulated annotator** (`eval/effort_proxy.py --detections eval/results/detector_open_vocab_<domain>.json --tag <domain>`):
actions per image, manual vs assisted, for several score thresholds, per domain. The cost model is an assumption – state it.

**(b) Real user study** (the stronger evidence) – use **two different domains** so it shows the general tool:
* Domain 1: 30 aquarium study images (open-vocabulary detector). Domain 2: 30 SKU tiles (custom model) – or another domain.
* Per domain: first half **Manual**, second half **Assisted** (or swap halves between people = counterbalancing).
* 3–5 warm-up images first (not logged). Type your name in *Annotator*, press **Done** after every image.
* Analysis: download *Worklog CSV* per project → `python eval/analyze_worklog.py --csv <file>`
  → median seconds and actions per image, Mann-Whitney U test, boxplot.
* Also report `GET /api/stats?project_id=`: share of proposals accepted unchanged / edited / deleted.

## 4. Failure cases
* SAM: `eval/results/failures/` (green = GT, red = prediction) – pick 3–4.
* Detector: screenshots from the app per domain – missed objects, duplicates, wrong label, cryptic label names
  (e.g. "WBC" without description), tiny or dense objects. Explain each.

## 5. Things to state honestly
* Zero-shot quality varies a lot between domains – that is the point of the domain table; the user can always correct,
  describe the label better, or train the custom model.
* Action counts are a proxy; wall-clock time includes thinking time.
* Small user study → report medians and the test, don't over-claim.
* Grounding DINO's pre-training data overlaps with everyday categories (COCO-like objects), so "street" is the
  easiest domain; underwater / microscopy / shelves are the real generalisation test.
