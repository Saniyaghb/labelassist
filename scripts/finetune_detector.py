"""Fine-tune the Faster R-CNN pre-labeler on YOUR corrected annotations (the 'learning loop').

1. Annotate images in LabelAssist, then export COCO (zip) and unzip it.
2. python scripts/finetune_detector.py --coco labelassist_coco/annotations.json \
        --root labelassist_coco --epochs 15
3. The checkpoint is written to data/weights/detector_finetuned.pt and is picked up automatically
   by the server after a restart (the sidebar/health endpoint shows 'finetuned').

Images are split 80/20 by image id (seed 0); the validation file names are written next to the
checkpoint so eval/detector_map.py can score exactly the held-out images.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2  # noqa: E402
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor  # noqa: E402
from torchvision.transforms.functional import to_tensor  # noqa: E402

from app import config  # noqa: E402


class CocoBoxes(torch.utils.data.Dataset):
    def __init__(self, coco, root, image_ids, cat_to_idx, train):
        self.root, self.cat_to_idx, self.train = Path(root), cat_to_idx, train
        self.images = {im["id"]: im for im in coco["images"] if im["id"] in image_ids}
        self.ids = sorted(self.images)
        self.anns = {i: [] for i in self.ids}
        for a in coco["annotations"]:
            if a["image_id"] in self.anns:
                self.anns[a["image_id"]].append(a)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        iid = self.ids[i]
        img = to_tensor(Image.open(self.root / self.images[iid]["file_name"]).convert("RGB"))
        boxes = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in self.anns[iid]]
        labels = [self.cat_to_idx[a["category_id"]] for a in self.anns[iid]]
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.train and random.random() < 0.5:  # horizontal flip
            img = img.flip(-1)
            W = img.shape[-1]
            boxes[:, [0, 2]] = W - boxes[:, [2, 0]]
        return img, {"boxes": boxes, "labels": torch.tensor(labels, dtype=torch.int64)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--root", required=True, help="folder that contains the 'images/' directory")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=2, help="raise if the lab GPU has >12 GB")
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--val-frac", type=float, default=0.1, help="held-out share; evaluate on a separate test subset for the final numbers")
    ap.add_argument("--out", default=str(config.FINETUNED_DETECTOR_PATH))
    a = ap.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    coco = json.load(open(a.coco))
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    cat_to_idx = {c["id"]: i + 1 for i, c in enumerate(cats)}  # 0 = background
    categories = ["__background__"] + [c["name"] for c in cats]

    img_ids = sorted(im["id"] for im in coco["images"])
    random.shuffle(img_ids)
    n_val = max(1, int(len(img_ids) * a.val_frac))
    val_ids, train_ids = set(img_ids[:n_val]), set(img_ids[n_val:])
    train = CocoBoxes(coco, a.root, train_ids, cat_to_idx, True)
    loader = torch.utils.data.DataLoader(train, batch_size=a.batch, shuffle=True, collate_fn=lambda b: tuple(zip(*b)))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, len(categories))
    model.to(device).train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=a.lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    for ep in range(a.epochs):
        tot = 0.0
        for imgs, tgts in loader:
            imgs = [i.to(device) for i in imgs]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            loss = sum(model(imgs, tgts).values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        sched.step()
        print(f"epoch {ep + 1}/{a.epochs}  loss {tot / max(1, len(loader)):.4f}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "categories": categories}, out)
    val_names = [im["file_name"] for im in coco["images"] if im["id"] in val_ids]
    (out.parent / "finetune_val_images.txt").write_text("\n".join(val_names))
    print("saved", out, "| held-out images listed in finetune_val_images.txt")


if __name__ == "__main__":
    main()
