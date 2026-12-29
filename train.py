"""python train.py data/  (expects data/train/<class>/ and data/val/<class>/)"""
import argparse, torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from model import build, TRAIN_TF, EVAL_TF

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("--arch", choices=["resnet", "vit"], default="resnet")
ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--no-pretrained", action="store_true")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
tr, va = ImageFolder(f"{a.data}/train", TRAIN_TF), ImageFolder(f"{a.data}/val", EVAL_TF)
assert tr.classes == va.classes, "train and val need the same class folders"
model = build(a.arch, len(tr.classes), not a.no_pretrained).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=3e-5 if a.arch == "vit" else 1e-4)
loss_fn = torch.nn.CrossEntropyLoss()
best = -1.0
for ep in range(a.epochs):
    model.train()
    for x, y in DataLoader(tr, batch_size=32, shuffle=True):
        opt.zero_grad(); loss_fn(model(x.to(dev)), y.to(dev)).backward(); opt.step()
    model.eval(); correct = 0
    with torch.no_grad():
        for x, y in DataLoader(va, batch_size=32):
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
    acc = correct / len(va)
    print(f"epoch {ep+1}: val accuracy {acc:.3f}")
    if acc > best:
        best = acc
        torch.save({"arch": a.arch, "classes": tr.classes, "state": model.state_dict()}, "model.pt")
