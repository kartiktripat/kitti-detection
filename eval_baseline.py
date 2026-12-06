import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

from eval_utils import evaluate, print_results
from kitti_dataset import KittiDetection, collate_fn

COCO_TO_KITTI = {3: 1, 1: 2, 2: 3}  # car, person, bicycle -> Car, Pedestrian, Cyclist

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).to(device)

val_loader = DataLoader(KittiDetection(split="val"), batch_size=4, shuffle=False, collate_fn=collate_fn)

result, preds, gts = evaluate(model, val_loader, device, label_map=COCO_TO_KITTI)
print_results(result)