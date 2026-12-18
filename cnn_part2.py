"""Deep Learning Lab | 1BF24AI035 | Q2: Residual CNNs and transfer learning on CIFAR-10."""

import csv
import hashlib
import pickle
import tarfile
from dataclasses import dataclass
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
BATCH = 128
CNN_EPOCHS = 5
TRANSFER_EPOCHS = 4
MOBILE_SIZE = 128
OUTPUT = Path("results")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_plot(fig, name):
    OUTPUT.mkdir(exist_ok=True)
    fig.savefig(OUTPUT / name, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


# 1. Download CIFAR-10 from the University of Toronto and read its six batches.
CIFAR_URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"
CIFAR_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"


def cifar_archive(root):
    """Check the entire archive before opening any of its Python objects."""
    path = Path(root) / "cifar-10-python.tar.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        torch.hub.download_url_to_file(CIFAR_URL, str(path), hash_prefix=CIFAR_SHA256,
                                       progress=False)
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != CIFAR_SHA256:
        raise ValueError(f"Invalid CIFAR-10 archive. Check or replace {path} and retry.")
    print("Verified CIFAR-10 archive:", path)
    return path


@dataclass
class Split:
    data: np.ndarray
    targets: np.ndarray
    classes: list[str]


def load_cifar10(root="./data"):
    path = cifar_archive(root)
    print("Dataset source:", CIFAR_URL)
    train_files = [f"data_batch_{i}" for i in range(1, 6)]
    wanted = train_files + ["test_batch", "batches.meta"]
    batches = {}
    # Read only the named files in memory. No extraction to disk is needed.
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and name in wanted:
                with archive.extractfile(member) as stream:
                    batches[name] = pickle.load(stream, encoding="latin1")
    classes = batches["batches.meta"]["label_names"]

    def combine(files):
        # Each CIFAR-10 row contains 1,024 red, 1,024 green and 1,024 blue bytes.
        pixels = np.concatenate([batches[f]["data"] for f in files])
        labels = np.concatenate([batches[f]["labels"] for f in files])
        return Split(pixels.reshape(-1, 3, 32, 32), labels, classes)

    training = combine(train_files)
    testing = combine(["test_batch"])
    print(f"CIFAR-10 | {len(training.targets):,} training images | "
          f"{len(testing.targets):,} test images")
    print("Classes:", ", ".join(classes))
    return training, testing


def random_crop(image):
    padded = F.pad(image, (4, 4, 4, 4), mode="reflect")
    top, left = torch.randint(0, 9, (2,)).tolist()
    return padded[:, top:top + 32, left:left + 32]


def augment_image(image):
    crop = random_crop(image)
    return crop.flip(-1) if torch.rand(()) < 0.5 else crop


# Random crops and flips are applied on each training access.
class Images(TensorDataset):
    def __init__(self, images, labels, augment=False):
        super().__init__(images, labels)
        self.augment = augment

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        if self.augment:
            image = augment_image(image)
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
        pixels = torch.from_numpy(dataset.data[ids])
        images = pixels.float().div_(255).contiguous(memory_format=torch.channels_last)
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


def example(split, names, label, number):
    """Pick a numbered example within a class, counting from 1, before augmentation."""
    images, labels = split.tensors
    indices = (labels == names.index(label)).nonzero(as_tuple=True)[0]
    return images[indices[number - 1]]


def show_augmentation(train, names):
    fig, axes = plt.subplots(2, 4, figsize=(8, 4.4), layout="constrained")
    fig.suptitle("CIFAR-10 training views", fontsize=15, weight="bold")
    for ax, title in zip(axes[0], ["Original", "Horizontal flip", "Random crop", "Crop + flip"]):
        ax.set_title(title, fontsize=11)
    for row, (label, number) in zip(axes, [("bird", 10), ("truck", 4)]):
        image = example(train, names, label, number)
        crop = random_crop(image)
        views = [image, image.flip(-1), crop, crop.flip(-1)]
        for ax, view in zip(row, views):
            ax.imshow(view.permute(1, 2, 0), interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            ax.set_frame_on(False)
        row[0].set_ylabel(label.capitalize(), weight="bold")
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


# 3. Build the MobileNetV3 Small feature extractor with PyTorch layers.
WEIGHTS_URL = "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth"


def mobile_conv(cin, cout, kernel, stride, activation=None, groups=1):
    layers = [nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
              nn.BatchNorm2d(cout, eps=0.001, momentum=0.01)]
    if activation is not None:
        layers.append(activation())
    return nn.Sequential(*layers)


class ChannelGate(nn.Module):
    """Squeeze spatial dimensions, then learn one scale per channel."""
    def __init__(self, channels, hidden):
        super().__init__()
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        summary = F.adaptive_avg_pool2d(x, 1)
        scale = F.hardsigmoid(self.fc2(F.relu(self.fc1(summary))))
        return x * scale


class MobileBlock(nn.Module):
    def __init__(self, cin, expanded, cout, kernel, stride, gate, activation):
        super().__init__()
        layers = []
        if expanded != cin:
            layers.append(mobile_conv(cin, expanded, 1, 1, activation))
        layers.append(mobile_conv(expanded, expanded, kernel, stride, activation,
                                  groups=expanded))
        if gate:
            layers.append(ChannelGate(expanded, gate))
        layers.append(mobile_conv(expanded, cout, 1, 1))
        self.block = nn.Sequential(*layers)
        self.skip = stride == 1 and cin == cout

    def forward(self, x):
        features = self.block(x)
        return x + features if self.skip else features


class MobileNetSmall(nn.Module):
    def __init__(self):
        super().__init__()
        # Each row gives expansion width, output width, kernel, stride and gate width.
        layout = [
            (16, 16, 3, 2, 8), (72, 24, 3, 2, 0), (88, 24, 3, 1, 0),
            (96, 40, 5, 2, 24), (240, 40, 5, 1, 64), (240, 40, 5, 1, 64),
            (120, 48, 5, 1, 32), (144, 48, 5, 1, 40), (288, 96, 5, 2, 72),
            (576, 96, 5, 1, 144), (576, 96, 5, 1, 144),
        ]
        layers = [mobile_conv(3, 16, 3, 2, nn.Hardswish)]
        cin = 16
        for i, (expanded, cout, kernel, stride, gate) in enumerate(layout):
            activation = nn.ReLU if i < 3 else nn.Hardswish
            layers.append(MobileBlock(cin, expanded, cout, kernel, stride, gate, activation))
            cin = cout
        layers.append(mobile_conv(cin, 576, 1, 1, nn.Hardswish))
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(576, 10)

    def forward(self, x):
        return self.classifier(self.avgpool(self.features(x)).flatten(1))


def transfer_pair():
    torch.manual_seed(SEED)
    frozen = MobileNetSmall()
    weights = torch.hub.load_state_dict_from_url(
        WEIGHTS_URL, map_location="cpu", check_hash=True, weights_only=True, progress=False
    )
    # Use all ImageNet feature weights and leave the ten-class head freshly initialized.
    features = {key.removeprefix("features."): value for key, value in weights.items()
                if key.startswith("features.")}
    frozen.features.load_state_dict(features, strict=True)
    frozen.features.requires_grad_(False)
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


# 5. Compare test accuracy and save the per-epoch measurements.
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

    fig, axes = plt.subplots(2, 1, figsize=(8.3, 4.8), layout="constrained")
    fig.suptitle("CIFAR-10  /  Test accuracy on 2,000 images", fontsize=15, weight="bold")
    for ax, pair, title, labels in [
        (axes[0], scores[:2], "A    Skip connections", ["Plain CNN", "Residual CNN"]),
        (axes[1], scores[2:], "B    MobileNetV3 Small", ["Frozen features", "Partial fine-tuning"]),
    ]:
        values = [row[-1] for row in pair]
        bars = ax.barh([1, 0], values, height=0.64, color=["#445777", "#007569"])
        ax.bar_label(bars, fmt="%.2f%%", padding=6, weight="bold")
        ax.set_yticks([1, 0], labels)
        ax.set(xlim=(0, 102), xticks=range(0, 101, 20))
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=9)
        delta = values[1] - values[0]
        ax.set_title(f"{delta:+.2f} percentage points", loc="right", fontsize=11,
                     color="#006857", pad=9)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dbe2e8")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    save_plot(fig, "part2_comparison.png")


# 6. Inspect the same image at three depths in the trained residual CNN.
def show_features(model, image, label):
    model.eval()
    with torch.no_grad():
        x = prepare(image.unsqueeze(0).to(DEVICE), mobile=False)
        early = model.features[:2](x)
        middle = model.features[2:4](early)
        late = model.features[4:](middle)
    fig, axes = plt.subplots(4, 3, figsize=(7.6, 8.6), layout="constrained")
    fig.suptitle("Residual CNN  /  Feature maps", fontsize=15, weight="bold")
    axes[0, 1].imshow(image.permute(1, 2, 0), interpolation="nearest")
    axes[0, 1].set_title("CIFAR-10 input  ·  " + label)
    for column, maps, title in zip(axes[1:].T, [early[0], middle[0], late[0]],
                                   ["First ReLU", "Block 1", "Block 3"]):
        size = maps.shape[-1]
        column[0].set_title(f"{title}  ·  {size} × {size}", fontsize=11, weight="bold")
        channels = maps.flatten(1).std(1).topk(3).indices.tolist()
        for ax, channel in zip(column, channels):
            ax.imshow(maps[channel].cpu(), cmap="magma", interpolation="nearest")
            ax.set_xlabel(f"Channel {channel}", fontsize=9)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.set_frame_on(False)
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
    samples = [("cat", 3), ("ship", 4), ("deer", 10), ("bird", 11)]
    fig, axes = plt.subplots(len(samples), 5, figsize=(10, 8.9), layout="constrained")
    fig.suptitle("Grad-CAM  /  Evidence for each prediction", fontsize=15, weight="bold")
    headers = ["True class", "Plain CNN", "Residual CNN", "Frozen", "Partial"]
    for ax, title in zip(axes[0], headers):
        ax.set_title(title, fontsize=11, weight="bold")
    for row, (label, number) in zip(axes, samples):
        image = example(test, names, label, number)
        rgb = image.permute(1, 2, 0).numpy()
        row[0].imshow(rgb, interpolation="nearest")
        row[0].set_xlabel(label, weight="bold")
        for ax, (mode, model) in zip(row[1:], models.items()):
            x = prepare(image.unsqueeze(0).to(DEVICE), mode in ("Frozen", "Partial"))
            heat, predicted = grad_cam(model, x)
            ax.imshow(rgb, extent=(0, 128, 128, 0), interpolation="bilinear")
            overlay = ax.imshow(heat, cmap="inferno", alpha=0.55, vmin=0, vmax=1,
                                extent=(0, 128, 128, 0))
            correct = names[predicted] == label
            ax.set_xlabel(names[predicted] if correct else names[predicted] + "  ×",
                          color="#006857" if correct else "#ad3018")
        for ax in row:
            ax.set(xticks=[], yticks=[])
            ax.set_frame_on(False)
    fig.colorbar(overlay, ax=axes, shrink=0.62, label="Relative response within each map")
    save_plot(fig, "grad_cam.png")


def main():
    torch.manual_seed(SEED)
    print("Device:", DEVICE)
    training, testing = load_cifar10()
    train, val, test, names = make_data(training, testing)
    del training, testing
    show_augmentation(train, names)

    plain, residual = scratch_pair()
    h1, s1 = compare({"Plain": plain, "Residual": residual}, train, val, test, CNN_EPOCHS)

    frozen, partial = transfer_pair()
    h2, s2 = compare({"Frozen": frozen, "Partial": partial}, train, val, test, TRANSFER_EPOCHS)
    report(h1 + h2, s1 + s2)

    airplane = example(test, names, "airplane", 5)
    show_features(residual, airplane, "airplane")
    models = {"Plain": plain, "Residual": residual, "Frozen": frozen, "Partial": partial}
    show_grad_cam(models, test, names)


if __name__ == "__main__":
    main()
