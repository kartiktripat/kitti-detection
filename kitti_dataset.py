from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as F

from kitti_labels import read_label_file

CLASS_TO_ID = {"Car": 1, "Pedestrian": 2, "Cyclist": 3}
ID_TO_CLASS = {v: k for k, v in CLASS_TO_ID.items()}


class KittiDetection(Dataset):
    def __init__(self, root="data", split="train"):
        self.root = Path(root)
        ids_file = self.root / "splits" / f"{split}.txt"
        self.ids = ids_file.read_text().split()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        image_path = self.root / "training" / "image_2" / f"{image_id}.png"
        label_path = self.root / "training" / "label_2" / f"{image_id}.txt"
        image = Image.open(image_path).convert("RGB")
        objects = read_label_file(label_path)

        boxes = []
        labels = []
        for obj in objects:
            if obj.label not in CLASS_TO_ID:
                continue
            left, top, right, bottom = obj.box
            if right <= left or bottom <= top:
                continue
            boxes.append([left, top, right, bottom])
            labels.append(CLASS_TO_ID[obj.label])

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        return F.pil_to_tensor(image).float() / 255.0, target


def collate_fn(batch):
    return tuple(zip(*batch))


if __name__ == "__main__":
    for split in ("train", "val"):
        dataset = KittiDetection(split=split)
        print(split, "size:", len(dataset))
    image, target = dataset[0]
    print("image:", tuple(image.shape), image.dtype)
    print("boxes:", tuple(target["boxes"].shape))
    print("labels:", target["labels"].tolist())