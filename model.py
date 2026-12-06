from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

NUM_CLASSES = 4  # background + Car, Pedestrian, Cyclist


def build_model():
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    return model


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    from kitti_dataset import KittiDetection, collate_fn

    model = build_model()
    print(model.roi_heads.box_predictor)
    loader = DataLoader(KittiDetection(split="train"), batch_size=2, collate_fn=collate_fn)
    images, targets = next(iter(loader))
    model.train()
    print({k: round(v.item(), 3) for k, v in model(list(images), list(targets)).items()})