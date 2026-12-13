import torch
from torch.utils.data import DataLoader

from eval_utils import evaluate
from kitti_dataset import KittiDetection, collate_fn
from model import build_model

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = build_model()
model.load_state_dict(torch.load("checkpoints/detector.pth", map_location="cpu"))
model.to(device)

val_loader = DataLoader(KittiDetection(split="val"), batch_size=4, shuffle=False, collate_fn=collate_fn)
result, preds, gts = evaluate(model, val_loader, device)
print("map", round(result["map"].item(), 3))

torch.save({"preds": preds, "gts": gts}, "outputs/val_preds.pt")