# Report outline (mapped to the assignment)

1. **Problem and target users** – labeling is the bottleneck of supervised CV, in every domain; users: students / small
   ML teams who need a detection or segmentation dataset for *their own* images and classes without a heavy tool.
   The two costly steps: drawing boxes, tracing masks.
2. **Features and why each helps** – table: feature → user problem → how it helps: projects with own label sets (any task);
   upload of any image type; box/polygon tools (baseline + corrections); Smart click (SAM); Auto pre-label with the
   open-vocabulary detector + confidence slider; "describe for the AI" per label; accept/review workflow (proposed vs accepted);
   COCO/YOLO export; worklog; optional custom model trained on your corrections (learning loop).
3. **Architecture and AI integration** – diagram: browser canvas ⇄ FastAPI ⇄ (SAM, Grounding DINO, optional Faster R-CNN,
   all in-process) + SQLite (projects, images, labels, annotations, worklog) + image folder. Explain: the project's label
   names become the detector's text prompt (no hard-coded classes); own post-processing (token scores → label, NMS);
   SAM image embedding cached per image, only the decoder runs per click; proposals stored as `proposed`, exported only
   after review; `source`/`edited` flags give acceptance statistics. Docker/GPU; no hosted API (course rule).
4. **Model choices and fine-tuning** – why an open-vocabulary detector (requirement: new classes + new image types without
   training) and why Grounding DINO-T (strong published zero-shot results, Apache-2.0, in Hugging Face Transformers, runs on CPU;
   alternatives considered: OWLv2 – same idea, also possible; YOLO-World – AGPL licence; fixed-class detectors such as
   COCO Faster R-CNN – fail the requirement because they only know their training classes).
   Why SAM ViT-B (class-agnostic, promptable; size/speed). Fine-tuning: Faster R-CNN on SKU-110K tiles as the optional
   learning loop for a hard domain – data, split, hyper-parameters, result (AP50 0.33 → 0.82).
5. **Evaluation** – zero-shot domain table, SAM clicks, fine-tuning gain, effort saved (simulated + user study on
   two domains), failure cases (see `EVALUATION_PROTOCOL.md`).
6. **Limitations** – see README; plus domain gaps (microscopy, cryptic names), single user, polygon simplification,
   proxy cost model, small study, global custom model.
7. **References**

## References (check the details against the sources before submitting)
* Kirillov, A. et al. (2023). *Segment Anything.* ICCV. – SAM.
* Liu, S. et al. (2024). *Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection.* ECCV. – open-vocabulary detector (weights `IDEA-Research/grounding-dino-tiny`, Apache-2.0).
* Ciaglia, F. et al. (2022). *Roboflow 100: A Rich, Multi-Domain Object Detection Benchmark.* arXiv:2211.13523 – test domains (HF mirror `Francesco/...`).
* Goldman, E. et al. (2019). *Precise Detection in Densely Packed Scenes.* CVPR. – SKU-110K.
* Ren, S., He, K., Girshick, R., Sun, J. (2015). *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks.* NeurIPS.
* Li, Y. et al. (2021). *Benchmarking Detection Transfer Learning with Vision Transformers.* arXiv:2111.11429 – recipe behind torchvision's `fasterrcnn_resnet50_fpn_v2`.
* Lin, T.-Y. et al. (2014). *Microsoft COCO: Common Objects in Context.* ECCV.
* Sofiiuk, K., Petrov, I., Konushin, A. (2022). *Reviving Iterative Training with Mask Guidance for Interactive Segmentation.* ICIP – click-simulation protocol, NoC metric.
* Wolf, T. et al. (2020). *Transformers: State-of-the-Art Natural Language Processing.* EMNLP (System Demonstrations) – Hugging Face Transformers.
* Paszke, A. et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS. · torchvision (maintainers/contributors, 2016–).
* Software: FastAPI, Uvicorn, Pydantic, OpenCV (Bradski 2000), Pillow, NumPy, pycocotools, pandas, SciPy, Matplotlib, SQLite, Docker – cite name, version and URL.
* Model weights: `facebook/sam-vit-base` and `IDEA-Research/grounding-dino-tiny` on Hugging Face; torchvision `FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1`.
* Software: Hugging Face `datasets` (loading Roboflow-100).
