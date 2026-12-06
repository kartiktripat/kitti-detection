import time

from torchmetrics.detection import MeanAveragePrecision
from kitti_dataset import ID_TO_CLASS, KittiDetection, collate_fn

import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

from kitti_dataset import KittiDetection, collate_fn

COCO_TO_KITTI = {3: 1, 1: 2, 2: 3}  # car, person, bicycle -> Car, Pedestrian, Cyclist

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).to(device).eval()
print({k: weights.meta["categories"][k] for k in COCO_TO_KITTI})

val_loader = DataLoader(KittiDetection(split="val"), batch_size=4, shuffle=False, collate_fn=collate_fn)


def to_kitti(output):
    out = {k: v.cpu() for k, v in output.items()}
    keep = torch.tensor([l in COCO_TO_KITTI for l in out["labels"].tolist()], dtype=torch.bool)
    labels = [COCO_TO_KITTI[l] for l in out["labels"][keep].tolist()]
    return {
        "boxes": out["boxes"][keep],
        "scores": out["scores"][keep],
        "labels": torch.tensor(labels, dtype=torch.int64),
    }


preds, gts = [], []
start = time.time()
with torch.no_grad():
    for images, targets in val_loader:
        outputs = model([img.to(device) for img in images])
        preds += [to_kitti(o) for o in outputs]
        gts += list(targets)
print(f"{len(preds)} images in {time.time() - start:.0f}s")

for class_id, name in [(1, "Car"), (2, "Pedestrian"), (3, "Cyclist")]:
    n_pred = sum((p["labels"] == class_id).sum().item() for p in preds)
    n_gt = sum((g["labels"] == class_id).sum().item() for g in gts)
    print(name, "predicted:", n_pred, "ground truth:", n_gt)

metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
metric.update(preds, gts)
result = metric.compute()

for key in ["map", "map_50", "map_75", "map_small", "map_medium", "map_large"]:
    print(key, round(result[key].item(), 3))
for class_id, ap in zip(result["classes"].tolist(), result["map_per_class"].tolist()):
    print(ID_TO_CLASS[class_id], round(ap, 3))