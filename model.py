import torch.nn as nn
from torchvision import models, transforms

# Where each class goes. Check these against local disposal rules.
BINS = {"cardboard": "dry recycling", "paper": "dry recycling", "plastic": "dry recycling",
        "metal": "dry recycling", "glass": "dry recycling (separate)", "organic": "wet / compost",
        "hazardous": "hazardous collection", "trash": "general waste"}

NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_TF = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.3, 0.3, 0.3),
    transforms.ToTensor(), NORM, transforms.RandomErasing(p=0.2)])
EVAL_TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), NORM])

def build(arch, n, pretrained=True):
    w = "DEFAULT" if pretrained else None
    if arch == "vit":
        m = models.vit_b_16(weights=w)
        m.heads.head = nn.Linear(m.heads.head.in_features, n)
    else:
        m = models.resnet18(weights=w)
        m.fc = nn.Linear(m.fc.in_features, n)
    return m

def decide(label, confidence, metal_sensor=False, threshold=0.6):
    """Rule-based fusion of the camera prediction and a metal sensor."""
    if label == "hazardous":
        return label, BINS[label]
    if metal_sensor:
        return "metal", BINS["metal"]
    if confidence < threshold:
        return "uncertain", "manual check"
    return label, BINS.get(label, "manual check")
