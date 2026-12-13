from collections import Counter

import matplotlib.pyplot as plt
import torch
from PIL import Image

from kitti_dataset import ID_TO_CLASS

rows = torch.load("outputs/rows.pt")
HEIGHTS = ["<25px", "25-40px", ">=40px"]
WHYS = ["found", "found below 0.5", "box taken by a neighbour", "never detected"]


def height_bucket(h):
    return "<25px" if h < 25 else "25-40px" if h < 40 else ">=40px"


fig, ax = plt.subplots(figsize=(7, 4))
for i, (label, name) in enumerate(ID_TO_CLASS.items()):
    recalls = []
    for b in HEIGHTS:
        hit = [r["found"] for r in rows if r["label"] == label and height_bucket(r["height"]) == b]
        recalls.append(sum(hit) / max(len(hit), 1))
    ax.bar([x + 0.27 * (i - 1) for x in range(3)], recalls, width=0.27, label=name)
ax.set_xticks(range(3), HEIGHTS)
ax.set_xlabel("object height in the image")
ax.set_ylabel("recall (score >= 0.5, IoU >= 0.5)")
ax.set_ylim(0, 1)
ax.legend()
fig.tight_layout()
fig.savefig("results/recall_by_height.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 3))
colors = dict(zip(WHYS, ["tab:green", "tab:orange", "tab:purple", "tab:red"]))
for i, (label, name) in enumerate(ID_TO_CLASS.items()):
    mine = [r for r in rows if r["label"] == label]
    left = 0
    for why in WHYS:
        share = sum(r["why"] == why for r in mine) / len(mine)
        ax.barh(i, share, left=left, color=colors[why], label=why if i == 0 else None)
        left += share
ax.set_yticks(range(3), list(ID_TO_CLASS.values()))
ax.set_xlabel("share of real objects")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8)
fig.tight_layout()
fig.savefig("results/why_missed.png", dpi=150)

misses = Counter(r["image"] for r in rows if not r["found"])
fig, axes = plt.subplots(2, 2, figsize=(12, 6))
for ax, (image_id, n) in zip(axes.flat, misses.most_common(4)):
    ax.imshow(Image.open(f"data/training/image_2/{image_id}.png"))
    for r in rows:
        if r["image"] == image_id:
            x1, y1, x2, y2 = r["box"]
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="lime" if r["found"] else "red", linewidth=1.5))
    ax.set_title(f"{image_id}: {n} missed (green found, red missed)", fontsize=9)
    ax.axis("off")
fig.tight_layout()
fig.savefig("results/worst_images.png", dpi=150)

print("misses by cause and height")
print(f"{'':<26}" + "".join(f"{b:>10}" for b in HEIGHTS))
for why in WHYS[1:]:
    print(f"{why:<26}" + "".join(f"{sum(r['why'] == why and height_bucket(r['height']) == b for r in rows):>10}" for b in HEIGHTS))