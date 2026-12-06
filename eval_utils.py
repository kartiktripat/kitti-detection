import torch
from torchmetrics.detection import MeanAveragePrecision

from kitti_dataset import ID_TO_CLASS


def evaluate(model, loader, device, label_map=None):
    """Run the model on every batch and score it. Returns (mAP result, preds, gts)."""
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for images, targets in loader:
            outputs = model([img.to(device) for img in images])
            for out in outputs:
                out = {k: v.cpu() for k, v in out.items()}
                if label_map is not None:
                    keep = torch.tensor([l in label_map for l in out["labels"].tolist()], dtype=torch.bool)
                    out = {k: v[keep] for k, v in out.items()}
                    out["labels"] = torch.tensor([label_map[l] for l in out["labels"].tolist()], dtype=torch.int64)
                preds.append(out)
            gts += list(targets)
    metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
    metric.update(preds, gts)
    return metric.compute(), preds, gts


def print_results(result):
    for key in ["map", "map_50", "map_75", "map_small", "map_medium", "map_large"]:
        print(key, round(result[key].item(), 3))
    per_class = dict(zip(result["classes"].tolist(), result["map_per_class"].tolist()))
    for class_id, ap in per_class.items():
        print(ID_TO_CLASS[class_id], round(ap, 3))
    print("Car+Pedestrian mean", round((per_class[1] + per_class[2]) / 2, 3))