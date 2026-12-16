"""Step 1 - Train the model on a B200 (run inside nvcr.io/nvidia/pytorch:<TAG>-py3).

Outputs (in ./artifacts):
  model.pt          trained weights
  test_images.npy   CIFAR-10 test set, float32 [10000,3,32,32] in [0,1]  (used by the clients)
  test_labels.npy   int64 [10000]
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision as tv
import torchvision.transforms as T

from model import CifarResNet9

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--batch-size", type=int, default=512)
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--data", default="./data")
p.add_argument("--out", default="./artifacts")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

torch.backends.cudnn.benchmark = True
dev = "cuda"

train_tf = T.Compose([T.RandomCrop(32, padding=4, padding_mode="reflect"),
                      T.RandomHorizontalFlip(), T.ToTensor()])
train_ds = tv.datasets.CIFAR10(args.data, train=True, download=True, transform=train_tf)
test_ds = tv.datasets.CIFAR10(args.data, train=False, download=True, transform=T.ToTensor())
train_dl = torch.utils.data.DataLoader(train_ds, args.batch_size, shuffle=True,
                                       num_workers=16, pin_memory=True, drop_last=True)
test_dl = torch.utils.data.DataLoader(test_ds, 1000, num_workers=8)

model = CifarResNet9().to(dev).to(memory_format=torch.channels_last)
opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                      weight_decay=5e-4, nesterov=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr * 10, epochs=args.epochs,
                                            steps_per_epoch=len(train_dl))
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)


def evaluate():
    model.eval()
    correct = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, y in test_dl:
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
    model.train()
    return correct / len(test_ds)


for epoch in range(args.epochs):
    t0 = time.time()
    for x, y in train_dl:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):  # BF16 on Blackwell tensor cores
            loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    print(f"epoch {epoch+1:2d}/{args.epochs}  loss {loss.item():.3f}  "
          f"test acc {evaluate():.4f}  ({time.time()-t0:.1f}s)")

torch.save(model.state_dict(), f"{args.out}/model.pt")

imgs = np.stack([test_ds[i][0].numpy() for i in range(len(test_ds))]).astype(np.float32)
labels = np.array(test_ds.targets, dtype=np.int64)
np.save(f"{args.out}/test_images.npy", imgs)
np.save(f"{args.out}/test_labels.npy", labels)
print("saved", f"{args.out}/model.pt", "and test set")
