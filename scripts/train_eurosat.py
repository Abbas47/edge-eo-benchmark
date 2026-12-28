"""Train a small land-cover classifier on EuroSAT RGB and export it to ONNX.

  pip install torch onnxscript
  python scripts/train_eurosat.py --data data/eurosat --model plain --output models

The exported graph takes float32 RGB in [0, 1], NCHW; normalisation is inside the graph.
The test split is never read here.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn


def block(a, b, stride, separable):
    if not separable:
        return [nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
    return [nn.Conv2d(a, a, 3, stride, 1, groups=a, bias=False), nn.BatchNorm2d(a), nn.ReLU(),
            nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]


class Net(nn.Module):
    def __init__(self, kind, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        separable = kind == "separable"
        w = (24, 48, 96, 192) if separable else (16, 32, 64, 128)
        layers = block(3, w[0], 1, False)
        for a, b in zip(w, w[1:]):
            layers += block(a, b, 2, separable)+block(b, b, 1, separable)
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(w[-1], 10)

    def forward(self, x):
        return self.head(self.body((x-self.mean)/self.std).mean((2, 3)))


def augment(x):
    """Flips and quarter turns: a nadir satellite patch has no natural 'up'."""
    if torch.rand(()) < .5:
        x = x.flip(3)
    x = torch.rot90(x, int(torch.randint(4, ())), (2, 3))
    return (x*(1+.2*(torch.rand(len(x), 1, 1, 1)-.5))).clamp(0, 1)


def accuracy(net, x, y):
    net.eval()
    with torch.no_grad():
        hits = sum(int((net(x[i:i+256].float()/255).argmax(1) == y[i:i+256]).sum()) for i in range(0, len(x), 256))
    return hits/len(x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", choices=("plain", "separable"), required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=47)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    with np.load(a.data / "train.npz") as d:
        x, y = torch.from_numpy(d["x"]), torch.from_numpy(d["labels"])
    order = torch.from_numpy(np.random.default_rng(a.seed).permutation(len(x)))
    val, train = order[:2000], order[2000:]  # validation is for monitoring, not for choosing an epoch
    sample = x[train[:4000]].float()/255
    net = Net(a.model, sample.mean((0, 2, 3)).tolist(), sample.std((0, 2, 3)).tolist())
    net = net.to(memory_format=torch.channels_last)
    batch = 128
    steps = a.epochs*(len(train)//batch)
    optimiser = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=5e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-3, total_steps=steps, pct_start=.15)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=.05)
    history, start = [], time.time()
    for epoch in range(a.epochs):
        net.train()
        shuffled = train[torch.randperm(len(train))]
        for i in range(0, len(train)-batch+1, batch):
            ids = shuffled[i:i+batch]
            loss = loss_fn(net(augment(x[ids].float()/255)), y[ids])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
        history.append(round(accuracy(net, x[val], y[val]), 4))
        print(f"{a.model} epoch {epoch+1}/{a.epochs} validation {history[-1]:.4f} {time.time()-start:.0f}s", flush=True)
    net.eval()
    path = a.output / f"eurosat-{a.model}-fp32.onnx"
    torch.onnx.export(net, (torch.zeros(2, 3, 64, 64),), str(path), input_names=["x"], output_names=["logits"],
                      dynamic_shapes={"x": {0: torch.export.Dim("N")}}, opset_version=18, external_data=False)
    (a.output / f"eurosat-{a.model}-training.json").write_text(json.dumps({
        "model": a.model, "parameters": sum(q.numel() for q in net.parameters()), "epochs": a.epochs, "seed": a.seed,
        "training_images": len(train), "validation_images": len(val), "validation_accuracy_by_epoch": history,
        "torch": torch.__version__, "training_seconds": round(time.time()-start)}, indent=2))


if __name__ == "__main__":
    main()
