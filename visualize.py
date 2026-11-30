import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

from kitti_labels import read_label_file

DATA = Path("data/training")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

COLORS = {"Car": "red", "Pedestrian": "lime", "Cyclist": "cyan"}


def draw(image_id):
    image = Image.open(DATA / "image_2" / f"{image_id}.png")
    objects = read_label_file(DATA / "label_2" / f"{image_id}.txt")

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.imshow(image)
    for obj in objects:
        left, top, right, bottom = obj.box
        color = COLORS.get(obj.label, "yellow")
        rect = patches.Rectangle(
            (left, top), right - left, bottom - top,
            linewidth=2, edgecolor=color, facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(left, top - 3, obj.label, color=color, fontsize=8)
    ax.axis("off")
    fig.savefig(OUT / f"{image_id}.png", bbox_inches="tight", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    ids = sys.argv[1:] or ["000000", "000004", "000008"]
    for image_id in ids:
        draw(image_id)
        print("saved", image_id)