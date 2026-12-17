"""Deep Learning Lab | 1BF24AI035 | Part 1: CIFAR-10 image classification."""

from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import ModelCard
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
BATCH_SIZE = 128
EPOCHS = 8
DATASET_ID = "uoft-cs/cifar10"
CARD_ID = "aaraki/vit-base-patch16-224-in21k-finetuned-cifar10"
OUTPUT = Path("results")


def save_plot(fig, filename):
    OUTPUT.mkdir(exist_ok=True)
    fig.savefig(OUTPUT / filename, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


# 1. Inspect a model card on the Hugging Face Hub.
def inspect_card():
    print("Example model card:", "https://huggingface.co/" + CARD_ID)
    print("This is a Vision Transformer. We train our own CNN from scratch.")
    try:
        card = ModelCard.load(CARD_ID)
    except (OSError, ValueError) as error:
        print("Card preview unavailable. Use the link above.", error)
        return
    print("License:", card.data.license)
    print("Datasets:", card.data.datasets)
    print("Metrics:", card.data.metrics)
    print("Sections:", [s[3:] for s in card.text.splitlines() if s.startswith("## ")])


# 2. Load balanced subsets and convert RGB images to PyTorch tensors.
def load_cifar10():
    data = load_dataset(DATASET_ID)
    names = data["train"].features["label"].names
    print(data)
    print("Classes:", ", ".join(names))
    train_labels = np.array(data["train"]["label"])
    test_labels = np.array(data["test"]["label"])
    rng = np.random.default_rng(SEED)
    train_ids, val_ids, test_ids = [], [], []

    for label in range(len(names)):
        ids = rng.permutation(np.flatnonzero(train_labels == label))
        train_ids.extend(ids[:1000])
        val_ids.extend(ids[1000:1200])
        test_ids.extend(rng.permutation(np.flatnonzero(test_labels == label))[:200])

    assert set(train_ids).isdisjoint(val_ids)
    assert (len(train_ids), len(val_ids), len(test_ids)) == (10000, 2000, 2000)
    train = data["train"].select(rng.permutation(train_ids))
    val = data["train"].select(rng.permutation(val_ids))
    test = data["test"].select(rng.permutation(test_ids))
    print(f"Training: {len(train)} | Validation: {len(val)} | Test: {len(test)}")
    return train, val, test, names


def make_loader(subset, shuffle=False):
    rows = subset[:]
    pixels = np.stack([np.asarray(img.convert("RGB")) for img in rows["img"]])
    # Change NHWC to NCHW, then scale pixels from [0, 255] to [-1, 1].
    images = torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 127.5 - 1
    labels = torch.tensor(rows["label"], dtype=torch.long)
    return DataLoader(TensorDataset(images, labels), batch_size=BATCH_SIZE, shuffle=shuffle)


# 3. Slide a kernel or pooling window over a single 2D image.
def output_size(n, k, stride, padding=0):
    if k < 1 or stride < 1 or padding < 0 or k > n + 2 * padding:
        raise ValueError("Check the window size, stride and padding.")
    return (n + 2 * padding - k) // stride + 1


def conv2d(image, kernel, stride=1, padding=0):
    """CNN convention: multiply by the kernel as written (cross-correlation)."""
    image = np.asarray(image, dtype=np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)
    h, w = image.shape
    kh, kw = kernel.shape
    oh = output_size(h, kh, stride, padding)
    ow = output_size(w, kw, stride, padding)
    padded = np.pad(image, padding, mode="constant")
    out = np.zeros((oh, ow), dtype=np.float32)
    for i in range(oh):
        for j in range(ow):
            r, c = i * stride, j * stride
            patch = padded[r:r + kh, c:c + kw]
            out[i, j] = np.sum(patch * kernel)
    return out


def max_pool2d(image, size=2, stride=2):
    image = np.asarray(image, dtype=np.float32)
    h, w = image.shape
    oh = output_size(h, size, stride)
    ow = output_size(w, size, stride)
    out = np.zeros((oh, ow), dtype=np.float32)
    for i in range(oh):
        for j in range(ow):
            r, c = i * stride, j * stride
            patch = image[r:r + size, c:c + size]
            out[i, j] = np.max(patch)
    return out


def numerical_example():
    image = np.arange(1, 17).reshape(4, 4)
    kernel = np.array([[1, 0], [0, -1]])
    print("Input:\n", image)
    print("Kernel:\n", kernel)
    print("Convolution:\n", conv2d(image, kernel))
    print("Max-pooling on the input:\n", max_pool2d(image))


# 4. Change one parameter at a time on the same CIFAR-10 image.
def explore_filters(example, names):
    original = example["img"]
    gray = np.asarray(original.convert("L"), dtype=np.float32)
    panels = [("RGB / " + names[example["label"]], original), ("Grayscale", gray)]
    print("Kernel   Stride   Padding   Output")
    for k, s, p in [(3, 1, 0), (5, 1, 0), (3, 2, 0), (3, 1, 1)]:
        kernel = np.ones((k, k)) / (k * k)
        result = conv2d(gray, kernel, stride=s, padding=p)
        print(f"{k} x {k}       {s}        {p}      {result.shape}")
        panels.append((f"Mean {k}×{k}  /  s={s}, p={p}", result))

    edge_filter = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    edges = np.abs(conv2d(gray, edge_filter, padding=1))
    pooled = max_pool2d(edges)
    panels.extend([("Vertical edges", edges), ("Max-pool 2×2  /  s=2", pooled)])
    print("Edge map:", edges.shape, "  Pooled map:", pooled.shape)

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8), layout="constrained")
    for i, (ax, (label, img)) in enumerate(zip(axes.flat, panels)):
        vmax = 255 if i < 6 else edges.max()
        ax.imshow(img, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
        h, w = np.shape(img)[:2]
        ax.set_title(f"{label}\n{h} × {w}", fontsize=10)
        ax.axis("off")
    save_plot(fig, "filters.png")


# 5. Build a small CNN with three convolution and pooling blocks.
class BasicCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )

        self.features = nn.Sequential(
            block(3, 32),     # 32 x 16 x 16
            block(32, 64),    # 64 x 8 x 8
            block(64, 128),   # 128 x 4 x 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128 * 4 * 4, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# 6. Train with gradients and evaluate with the weights frozen.
def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss, correct = 0.0, 0
    predictions = []

    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()

            predicted = logits.argmax(dim=1)
            total_loss += loss.item() * len(y)
            correct += (predicted == y).sum().item()
            predictions.extend(predicted.tolist())

    n = len(loader.dataset)
    return total_loss / n, 100 * correct / n, predictions


def train_model(model, train_loader, val_loader, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    history = []
    best_acc = -1
    print("Epoch   Train loss   Val loss   Train acc    Val acc")
    for epoch in range(1, EPOCHS + 1):
        tl, ta, _ = run_epoch(model, train_loader, device, optimizer)
        vl, va, _ = run_epoch(model, val_loader, device)
        scheduler.step()
        history.append([epoch, tl, vl, ta, va])
        print(f"{epoch:3d}       {tl:.4f}      {vl:.4f}     {ta:6.2f}%     {va:6.2f}%")
        if va > best_acc:
            best_acc, best_epoch = va, epoch
            best_weights = deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    print(f"Restored epoch {best_epoch} with {best_acc:.2f}% validation accuracy.")
    return np.array(history)


# 7. Show learning curves and predictions from the held-out test set.
def plot_history(history):
    OUTPUT.mkdir(exist_ok=True)
    np.savetxt(OUTPUT / "history.csv", history, delimiter=",", comments="",
               fmt=["%d", "%.6f", "%.6f", "%.2f", "%.2f"],
               header="epoch,train_loss,val_loss,train_accuracy_pct,val_accuracy_pct")
    epoch, tl, vl, ta, va = history.T
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, train, val, title in zip(axes, [tl, ta], [vl, va], ["Cross-entropy loss", "Accuracy (%)"]):
        ax.plot(epoch, train, "o-", color="#2452a3", label="Training")
        ax.plot(epoch, val, "s-", color="#b84c19", label="Validation")
        ax.set(xlabel="Epoch", title=title, xticks=epoch)
        ax.grid(alpha=0.2)
        ax.legend()
    save_plot(fig, "learning_curves.png")


def evaluate_test(model, test, names, device):
    loss, accuracy, predicted = run_epoch(model, make_loader(test), device)
    actual = np.array(test["label"])
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    print(f"Test loss: {loss:.4f} | Test accuracy: {accuracy:.2f}% "
          f"({matrix.trace()}/{len(test)})")
    print("Confusion matrix (rows = actual, columns = predicted):\n", matrix)
    OUTPUT.mkdir(exist_ok=True)
    np.savetxt(OUTPUT / "confusion_matrix.csv", matrix, fmt="%d",
               delimiter=",", header=",".join(names), comments="")

    # Display the first test example from each class, including mistakes.
    fig, axes = plt.subplots(2, 5, figsize=(11, 5), layout="constrained")
    for label, ax in enumerate(axes.flat):
        i = int(np.flatnonzero(actual == label)[0])
        guess = predicted[i]
        ax.imshow(test[i]["img"], interpolation="nearest")
        color = "#08705b" if guess == label else "#b52b33"
        ax.set_title(f"True: {names[label]}\nPredicted: {names[guess]}", color=color, fontsize=10)
        ax.axis("off")
    save_plot(fig, "predictions.png")


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    inspect_card()
    train, val, test, names = load_cifar10()
    numerical_example()
    explore_filters(train[0], names)

    train_loader = make_loader(train, shuffle=True)
    val_loader = make_loader(val)
    model = BasicCNN().to(device)
    print(model)
    history = train_model(model, train_loader, val_loader, device)
    plot_history(history)
    evaluate_test(model, test, names, device)


if __name__ == "__main__":
    main()
