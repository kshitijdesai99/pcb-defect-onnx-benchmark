"""Fully convolutional binary detector using neighboring pixels across grid lines."""

import argparse

import numpy as np
import torch
from precision_experiment import CACHE, extract_tiles, pixels, splits, tensor
from torch import nn


def prepare(boards):
    data = []
    for board in boards:
        t = extract_tiles([board])
        data.append(tensor(pixels(t.temp_tiles), pixels(t.test_tiles)))
    return torch.from_numpy(np.stack(data))


def network():
    layers = []
    for i in range(5):
        layers.extend(
            [
                nn.Conv2d(4 if i == 0 else 16, 16, 3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(),
            ]
        )
    return nn.Sequential(*layers, nn.Conv2d(16, 1, 1), nn.MaxPool2d(16))


@torch.no_grad()
def scores(net, x, device):
    net.eval()
    out = []
    for batch in x.split(16):
        b = batch.to(device)
        out.append(
            torch.stack([torch.rot90(net(torch.rot90(b, j, (2, 3))), -j, (2, 3)) for j in range(4)])
            .mean(0)
            .cpu()
        )
    return torch.cat(out).numpy().ravel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "export"])
    parser.add_argument("--centers", action="store_true")
    args = parser.parse_args()
    dense = args.centers
    tag = "centers" if dense else "cnn"
    torch.manual_seed(43 if dense else 42)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = network().to(device)
    if args.stage == "export":
        net.load_state_dict(torch.load(CACHE / f"{tag}.pt", map_location=device, weights_only=True))
        torch.onnx.export(
            net.cpu().eval(),
            torch.zeros(4, 4, 160, 160),
            f"artifacts/context_{tag}.onnx",
            input_names=["views"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
        return
    tr, v = splits()
    x = prepare(tr).to(device)
    y = torch.tensor(
        np.load(CACHE / "train.npy")[:, 0] > 0, dtype=torch.float32, device=device
    ).reshape(-1, 1, 10, 10)
    if dense:
        # Supervise the location of each defect, using only training boxes.
        target = np.zeros((len(tr), 1, 160, 160), dtype="f")
        for i, board in enumerate(tr):
            for box in board.boxes:
                target[i, 0, min(159, (box.y1 + box.y2) // 8), min(159, (box.x1 + box.x2) // 8)] = 1
        from scipy.ndimage import gaussian_filter

        y = torch.tensor(
            np.minimum(1, gaussian_filter(target, (0, 0, 1.35, 1.35)) * 12), device=device
        )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24, eta_min=0.0002)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([30.0 if dense else 4.0], device=device))
    for epoch in range(24):
        net.train()
        for idx in torch.randperm(len(x)).split(16):
            a, b = x[idx], y[idx]
            j = int(torch.randint(4, ()).item())
            if torch.rand(()) < 0.5:
                a, b = a.flip(2), b.flip(2)
            opt.zero_grad()
            detector = net[:-1] if dense else net
            loss = loss_fn(detector(torch.rot90(a, j, (2, 3))), torch.rot90(b, j, (2, 3)))
            loss.backward()
            opt.step()
        lr.step()
        print(epoch, float(loss.detach()), flush=True)
    torch.save(net.cpu().state_dict(), CACHE / f"{tag}.pt")
    net.to(device)
    np.save(CACHE / f"val_{tag}.npy", scores(net, prepare(v), device))


if __name__ == "__main__":
    main()
