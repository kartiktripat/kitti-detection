from collections import Counter

import torch
from torchvision.ops import box_iou

from kitti_dataset import CLASS_TO_ID, ID_TO_CLASS, KittiDetection
from kitti_labels import read_label_file

SCORE = 0.5  # keep predictions at least this confident
IOU = 0.5  # overlap needed to count as a match
LOOSE = 0.1  # overlap that still means "right object, badly boxed"


def classify(iou_row, gt_labels, label, used):
    same = gt_labels == label
    free = same & (iou_row >= IOU)
    for g in used:
        free[g] = False
    if free.any():
        return "correct", (iou_row * free).argmax().item()
    if (same & (iou_row >= IOU)).any():
        return "duplicate", None
    if ((~same) & (iou_row >= IOU)).any():
        return "wrong class", None
    if (same & (iou_row >= LOOSE)).any():
        return "loose box", None
    return "false alarm", None


data = torch.load("outputs/val_preds.pt")
preds, gts = data["preds"], data["gts"]
ids = KittiDetection(split="val").ids

outcomes = Counter()
rows = []  # one dict per real object
for image_id, pred, gt in zip(ids, preds, gts):
    order = pred["scores"].argsort(descending=True)
    keep = order[pred["scores"][order] >= SCORE]
    boxes, labels = pred["boxes"][keep], pred["labels"][keep]
    ious = box_iou(boxes, gt["boxes"])
    used = set()
    for p in range(len(boxes)):
        label = labels[p].item()
        outcome, g = classify(ious[p], gt["labels"], label, used)
        if g is not None:
            used.add(g)
        outcomes[(label, outcome)] += 1

    objs = [
        o for o in read_label_file(f"data/training/label_2/{image_id}.txt")
        if o.label in CLASS_TO_ID and o.box[2] > o.box[0] and o.box[3] > o.box[1]
    ]
    assert len(objs) == len(gt["labels"])
    all_ious = box_iou(pred["boxes"], gt["boxes"])
    for g, label in enumerate(gt["labels"].tolist()):
        close = (pred["labels"] == label) & (all_ious[:, g] >= IOU)
        rows.append({
            "label": label,
            "found": g in used,
            "best_score": pred["scores"][close].max().item() if close.any() else 0.0,
            "height": (gt["boxes"][g, 3] - gt["boxes"][g, 1]).item(),
            "occluded": objs[g].occluded,
            "truncated": objs[g].truncated,
            "image": image_id,
            "box": gt["boxes"][g].tolist(),
        })

gt_total = Counter(r["label"] for r in rows)
gt_missed = Counter(r["label"] for r in rows if not r["found"])

kinds = ["correct", "wrong class", "loose box", "duplicate", "false alarm"]
print(f"score >= {SCORE}, IoU >= {IOU}")
print(f"{'class':<11}{'GT':>6}{'missed':>8}" + "".join(f"{k:>13}" for k in kinds) + f"{'precision':>11}{'recall':>8}")
for label, name in ID_TO_CLASS.items():
    counts = [outcomes[(label, k)] for k in kinds]
    assert counts[0] == gt_total[label] - gt_missed[label]
    row = f"{name:<11}{gt_total[label]:>6}{gt_missed[label]:>8}" + "".join(f"{c:>13}" for c in counts)
    print(row + f"{counts[0] / max(sum(counts), 1):>11.2f}{counts[0] / gt_total[label]:>8.2f}")


def why_missed(r):
    if r["best_score"] == 0:
        return "never detected"
    return "found below 0.5" if r["best_score"] < SCORE else "box taken by a neighbour"


print("\nwhy objects were missed")
for label, name in ID_TO_CLASS.items():
    print(name, dict(Counter(why_missed(r) for r in rows if r["label"] == label and not r["found"])))

slices = {
    "box height": (lambda r: "<25px" if r["height"] < 25 else "25-40px" if r["height"] < 40 else ">=40px", ["<25px", "25-40px", ">=40px"]),
    "occlusion": (lambda r: f"level {r['occluded']}", ["level 0", "level 1", "level 2", "level 3"]),
    "truncation": (lambda r: "0" if r["truncated"] == 0 else "<=0.3" if r["truncated"] <= 0.3 else ">0.3", ["0", "<=0.3", ">0.3"]),
}
for title, (bucket, names) in slices.items():
    print(f"\nrecall by {title} (found/total)")
    print(f"{'class':<11}" + "".join(f"{n:>16}" for n in names))
    for label, cname in ID_TO_CLASS.items():
        cells = []
        for n in names:
            hit = [r["found"] for r in rows if r["label"] == label and bucket(r) == n]
            cells.append(f"{sum(hit)}/{len(hit)} ({sum(hit) / max(len(hit), 1):.0%})")
        print(f"{cname:<11}" + "".join(f"{c:>16}" for c in cells))


for r in rows:
    r["why"] = "found" if r["found"] else why_missed(r)
torch.save(rows, "outputs/rows.pt")