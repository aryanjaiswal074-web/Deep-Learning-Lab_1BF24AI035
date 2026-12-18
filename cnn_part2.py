"""Deep Learning Lab | 1BF24AI035 | Q2: Residual CNNs and transfer learning on CIFAR-10."""

import csv
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

SEED = 42
BATCH = 128
CNN_EPOCHS = 5
TRANSFER_EPOCHS = 4
MOBILE_SIZE = 128
OUTPUT = Path("results")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AUGMENT = transforms.Compose([
    transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
    transforms.RandomHorizontalFlip(p=0.5),
])


def save_plot(fig, name):
    OUTPUT.mkdir(exist_ok=True)
    fig.savefig(OUTPUT / name, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


# 1. Load the official CIFAR-10 training and test sets with torchvision.
def load_cifar10(root="./data"):
    training = datasets.CIFAR10(root=root, train=True, download=True)
    testing = datasets.CIFAR10(root=root, train=False, download=True)
    print(f"CIFAR-10 | {len(training):,} training images | {len(testing):,} test images")
    print("Classes:", ", ".join(training.classes))
    return training, testing


# Random crops and flips are applied on each training access.
class Images(TensorDataset):
    def __init__(self, images, labels, augment=False):
        super().__init__(images, labels)
        self.augment = augment

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        if self.augment:
            image = AUGMENT(image)
        return image, label


def make_data(training, testing):
    """Choose 1,000 train, 200 validation and 200 test images per class."""
    rng = np.random.default_rng(SEED)
    train_labels = np.asarray(training.targets)
    test_labels = np.asarray(testing.targets)
    train_ids, val_ids, test_ids = [], [], []
    for label in range(10):
        pool = rng.permutation(np.flatnonzero(train_labels == label))
        held_out = rng.permutation(np.flatnonzero(test_labels == label))
        train_ids.extend(pool[:1000])
        val_ids.extend(pool[1000:1200])
        test_ids.extend(held_out[:200])

    assert set(train_ids).isdisjoint(val_ids)
    assert (len(train_ids), len(val_ids), len(test_ids)) == (10000, 2000, 2000)

    def subset(dataset, indices, augment=False):
        ids = rng.permutation(indices)
        # torchvision stores CIFAR-10 as RGB uint8 arrays in NHWC order.
        pixels = torch.from_numpy(dataset.data[ids]).permute(0, 3, 1, 2)
        images = pixels.float().div_(255)
        labels = torch.tensor(np.asarray(dataset.targets)[ids], dtype=torch.long)
        return Images(images, labels, augment)

    train = subset(training, train_ids, augment=True)
    val = subset(training, val_ids)
    test = subset(testing, test_ids)
    print(f"Train: {len(train)} | Validation: {len(val)} | Test: {len(test)}")
    return train, val, test, training.classes


def prepare(x, mobile):
    if mobile:
        # A smaller input keeps the classroom experiment affordable on a CPU.
        x = F.interpolate(x, size=(MOBILE_SIZE, MOBILE_SIZE), mode="bilinear",
                          align_corners=False)
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x = (x - mean) / std
    else:
        x = 2 * x - 1
    return x.contiguous(memory_format=torch.channels_last)


def show_augmentation(train):
    original = train.tensors[0][0]
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.6), layout="constrained")
    for i, ax in enumerate(axes):
        image = original if i == 0 else AUGMENT(original)
        ax.imshow(image.permute(1, 2, 0), interpolation="nearest")
        ax.set_title("Original" if i == 0 else f"Training view {i}")
        ax.axis("off")
    save_plot(fig, "augmentation.png")


# 2. Only the identity addition differs between the two networks.
def conv_bn(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
    )


class Block(nn.Module):
    def __init__(self, channels, residual):
        super().__init__()
        self.residual = residual
        self.path = nn.Sequential(
            conv_bn(channels, channels), nn.ReLU(), conv_bn(channels, channels)
        )

    def forward(self, x):
        out = self.path(x)
        if self.residual:
            out = out + x
        return F.relu(out)


class SmallCNN(nn.Module):
    def __init__(self, residual):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 24), nn.ReLU(), nn.MaxPool2d(2),     # 24 x 16 x 16
            Block(24, residual),
            conv_bn(24, 48), nn.ReLU(), nn.MaxPool2d(2),    # 48 x 8 x 8
            Block(48, residual), Block(48, residual),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(48, 10)

    def forward(self, x):
        maps = self.features(x)
        return self.classifier(self.avgpool(maps).flatten(1))


def scratch_pair():
    torch.manual_seed(SEED)
    plain = SmallCNN(residual=False)
    residual = SmallCNN(residual=True)
    residual.load_state_dict(plain.state_dict())
    return plain, residual


# 3. Start both MobileNetV3 models from identical ImageNet features and heads.
def transfer_pair():
    torch.manual_seed(SEED)
    frozen = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    frozen.features.requires_grad_(False)
    frozen.classifier = nn.Linear(frozen.classifier[0].in_features, 10)
    partial = deepcopy(frozen)
    partial.features[-2:].requires_grad_(True)
    return frozen, partial


def set_mode(model, mode, training):
    model.train(training)
    if training and mode in ("Frozen", "Partial"):
        # Freezing parameters alone would still update BatchNorm running statistics.
        model.features.eval()
        if mode == "Partial":
            model.features[-2:].train()


def make_optimizer(model, mode):
    if mode == "Frozen":
        return torch.optim.Adam(model.classifier.parameters(), lr=0.003)
    if mode == "Partial":
        return torch.optim.Adam([
            {"params": model.classifier.parameters(), "lr": 0.003},
            {"params": model.features[-2:].parameters(), "lr": 0.0003},
        ])
    return torch.optim.Adam(model.parameters(), lr=0.002)


# 4. Select a checkpoint on validation accuracy. Test only after selection.
def epoch_pass(model, loader, mode, optimizer=None):
    training = optimizer is not None
    set_mode(model, mode, training)
    mobile = mode in ("Frozen", "Partial")
    total_loss, correct = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = prepare(x.to(DEVICE), mobile), y.to(DEVICE)
            if training:
                optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
    return total_loss / len(loader.dataset), correct * 100 / len(loader.dataset)


def fit(model, mode, train, val, test, epochs):
    # Reset both the augmentation RNG and the shuffle order for each experiment.
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train, batch_size=BATCH, shuffle=True, generator=generator)
    val_loader = DataLoader(val, batch_size=BATCH)
    test_loader = DataLoader(test, batch_size=BATCH)
    model.to(device=DEVICE, memory_format=torch.channels_last)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = make_optimizer(model, mode)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history, best = [], -1
    print(f"\n{mode} | {count:,} trainable parameters")
    for epoch in range(1, epochs + 1):
        tl, ta = epoch_pass(model, train_loader, mode, optimizer)
        vl, va = epoch_pass(model, val_loader, mode)
        scheduler.step()
        history.append([mode, epoch, tl, ta, vl, va])
        print(f"Epoch {epoch} | loss {tl:.4f} | train {ta:.2f}% | val {va:.2f}%")
        if va > best:
            best, selected = va, epoch
            state = deepcopy(model.state_dict())

    model.load_state_dict(state)
    loss, accuracy = epoch_pass(model, test_loader, mode)
    print(f"Best epoch {selected} | test loss {loss:.4f} | test {accuracy:.2f}%")
    return history, [mode, count, selected, best, loss, accuracy]


def compare(models, train, val, test, epochs):
    histories, scores = [], []
    for mode, model in models.items():
        history, score = fit(model, mode, train, val, test, epochs)
        histories.extend(history)
        scores.append(score)
    print(f"Test accuracy change ({scores[1][0]} minus {scores[0][0]}): "
          f"{scores[1][-1] - scores[0][-1]:+.2f} percentage points")
    return histories, scores


# 5. Plot the learning curves and save the measured results.
def report(history, scores):
    OUTPUT.mkdir(exist_ok=True)
    for filename, header, rows in [
        ("part2_history.csv", ["model", "epoch", "train_loss", "train_acc_pct",
                               "val_loss", "val_acc_pct"], history),
        ("part2_scores.csv", ["model", "trainable", "best_epoch", "val_acc_pct",
                              "test_loss", "test_acc_pct"], scores),
    ]:
        with (OUTPUT / filename).open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    colors = ["#265696", "#b34a19"]
    for ax, pair, title in zip(axes, [scores[:2], scores[2:]],
                               ["Skip connections", "MobileNetV3 Small"]):
        for color, score in zip(colors, pair):
            name = score[0]
            values = [row[-1] for row in history if row[0] == name]
            epochs = list(range(1, len(values) + 1))
            ax.plot(epochs, values, "o-", color=color,
                    label=f"{name}  |  test {score[-1]:.2f}%")
            ax.scatter(score[2], score[3], s=130, facecolors="none", edgecolors=color)
        ax.set(title=title, xlabel="Epoch", ylabel="Validation accuracy (%)", xticks=epochs)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9, loc="lower right")
    save_plot(fig, "part2_comparison.png")


# 6. Compare early and late channels in the trained residual network.
def show_features(model, image, label):
    model.eval()
    with torch.no_grad():
        x = prepare(image.unsqueeze(0).to(DEVICE), mobile=False)
        early = model.features[:2](x)
        late = model.features[2:](early)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5), layout="constrained")
    for row, maps, title in zip(axes, [early[0], late[0]], ["Early", "Late"]):
        row[0].imshow(image.permute(1, 2, 0))
        row[0].set_title(f"Input / {label}", fontsize=10)
        # Select channels with the greatest spatial variation.
        channels = maps.flatten(1).std(1).topk(4).indices.tolist()
        for ax, channel in zip(row[1:], channels):
            ax.imshow(maps[channel].cpu(), cmap="viridis", interpolation="nearest")
            ax.set_title(f"{title} {channel}  /  {maps.shape[-1]}×{maps.shape[-1]}", fontsize=9)
        for ax in row:
            ax.axis("off")
    save_plot(fig, "feature_maps.png")


# 7. Grad-CAM uses the gradient of a selected logit with respect to feature maps.
def grad_cam(model, x, target=None):
    """Explain one input using its predicted class or a supplied class index."""
    model.eval()
    if x.shape[0] != 1:
        raise ValueError("Grad-CAM expects one image at a time.")
    # Starting a fresh gradient graph here also works for a frozen backbone.
    with torch.no_grad():
        maps = model.features(x)
    maps = maps.detach().requires_grad_(True)
    logits = model.classifier(model.avgpool(maps).flatten(1))
    if target is None:
        target = logits[0].argmax().item()
    gradients = torch.autograd.grad(logits[0, target], maps)[0]
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    heat = F.relu((weights * maps.detach()).sum(dim=1, keepdim=True))
    heat = F.interpolate(heat, size=(128, 128), mode="bilinear", align_corners=False)
    heat = heat / heat.max().clamp_min(1e-8)
    return heat[0, 0].cpu().numpy(), target


def show_grad_cam(models, test, names):
    images, labels = test.tensors
    fig, axes = plt.subplots(3, 4, figsize=(9, 7.4), layout="constrained")
    for row, label in zip(axes, [1, 6, 7]):
        index = (labels == label).nonzero()[0].item()
        image = images[index]
        rgb = image.permute(1, 2, 0).numpy()
        row[0].imshow(rgb, interpolation="nearest")
        row[0].set_title("True / " + names[label], fontsize=10)
        for ax, (mode, model) in zip(row[1:], models.items()):
            x = prepare(image.unsqueeze(0).to(DEVICE), mode != "Residual")
            heat, predicted = grad_cam(model, x)
            ax.imshow(rgb, extent=(0, 128, 128, 0), interpolation="bilinear")
            overlay = ax.imshow(heat, cmap="inferno", alpha=0.50, vmin=0, vmax=1,
                                extent=(0, 128, 128, 0))
            ax.set_title(f"{mode} / {names[predicted]}", fontsize=10)
        for ax in row:
            ax.axis("off")
    fig.colorbar(overlay, ax=axes, shrink=0.68, label="Relative Grad-CAM response")
    save_plot(fig, "grad_cam.png")


def main():
    torch.manual_seed(SEED)
    print("Device:", DEVICE)
    training, testing = load_cifar10()
    train, val, test, names = make_data(training, testing)
    del training, testing
    show_augmentation(train)

    plain, residual = scratch_pair()
    h1, s1 = compare({"Plain": plain, "Residual": residual}, train, val, test, CNN_EPOCHS)

    frozen, partial = transfer_pair()
    h2, s2 = compare({"Frozen": frozen, "Partial": partial}, train, val, test, TRANSFER_EPOCHS)
    report(h1 + h2, s1 + s2)

    images, labels = test.tensors
    show_features(residual, images[0], names[labels[0].item()])
    show_grad_cam({"Residual": residual, "Frozen": frozen, "Partial": partial}, test, names)


if __name__ == "__main__":
    main()
