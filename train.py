import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from eval_utils import evaluate, print_results
from kitti_dataset import KittiDetection, collate_fn
from model import build_model

EPOCHS = 10  # first run is a 1-epoch check of the whole loop; raise to 10 after it works

torch.manual_seed(42)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = build_model().to(device)
train_loader = DataLoader(KittiDetection(split="train"), batch_size=4, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(KittiDetection(split="val"), batch_size=4, shuffle=False, collate_fn=collate_fn)
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
Path("checkpoints").mkdir(exist_ok=True)

for epoch in range(EPOCHS):
    model.train()  # evaluate() leaves the model in eval mode
    start = time.time()
    total = 0.0
    for images, targets in train_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss = sum(model(images, targets).values())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    print(f"epoch {epoch + 1}/{EPOCHS} train loss {total / len(train_loader):.3f} ({time.time() - start:.0f}s)")
    result, _, _ = evaluate(model, val_loader, device)
    print_results(result)
    torch.save(model.state_dict(), "checkpoints/detector.pth")