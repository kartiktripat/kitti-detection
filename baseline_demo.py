import torch
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

from kitti_dataset import KittiDetection

weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
model.eval()

categories = weights.meta["categories"]
dataset = KittiDetection(split="val")
image, target = dataset[0]

with torch.no_grad():
    output = model([image])[0]

print("real objects (KITTI ids):", target["labels"].tolist())
for box, label, score in zip(output["boxes"], output["labels"], output["scores"]):
    if score >= 0.5:
        print(categories[label], round(score.item(), 2), [round(v) for v in box.tolist()])
        