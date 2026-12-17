"""Deep Learning Lab | 1BF24AI035 | Part 3A: AG News and a gated TextCNN."""

import csv
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
MAX_LEN = 64
VOCAB_LIMIT = 20000
DIM, FILTERS = 48, 32
WIDTHS = (3, 4, 5)
EPOCHS, BATCH = 4, 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT = Path("results")


# 1. Split first, learn the vocabulary from training text, then encode all splits.
def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())[:MAX_LEN]


def vocabulary(texts):
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, _ in counts.most_common(VOCAB_LIMIT - 2):
        vocab[word] = len(vocab)
    return vocab


def encode(texts, labels, vocab):
    ids = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
    for i, text in enumerate(texts):
        row = [vocab.get(word, 1) for word in tokenize(text)]
        ids[i, :len(row)] = row
    return TensorDataset(torch.from_numpy(ids), torch.as_tensor(labels, dtype=torch.long))


def load_news():
    data = load_dataset("fancyzhx/ag_news")
    names = data["train"].features["label"].names
    raw = data["train"][:]
    labels = np.array(raw["label"])
    rng = np.random.default_rng(SEED)
    train_ids, val_ids = [], []
    for label in range(4):
        ids = rng.permutation(np.flatnonzero(labels == label))
        val_ids.extend(ids[:2000])
        train_ids.extend(ids[2000:])
    assert set(train_ids).isdisjoint(val_ids)
    train_text = [raw["text"][i] for i in train_ids]
    val_text = [raw["text"][i] for i in val_ids]
    vocab = vocabulary(train_text)
    train = encode(train_text, labels[train_ids], vocab)
    val = encode(val_text, labels[val_ids], vocab)
    test_data = data["test"][:]
    test = encode(test_data["text"], test_data["label"], vocab)
    print("Topics:", ", ".join(names))
    print(f"Train {len(train):,} | Validation {len(val):,} | Test {len(test):,}")
    print(f"Vocabulary: {len(vocab):,} | Maximum tokens: {MAX_LEN}")
    return train, val, test, names, len(vocab)


# 2. Baseline and multi-kernel CNN. Index zero is always right padding.
class MeanEmbedding(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, DIM, padding_idx=0)
        self.head = nn.Linear(DIM, 4)

    def forward(self, ids):
        mask = (ids != 0).unsqueeze(-1)
        total = (self.embedding(ids) * mask).sum(dim=1)
        mean = total / mask.sum(dim=1).clamp_min(1)
        return self.head(mean)


class TextCNN(nn.Module):
    def __init__(self, size, gated=False):
        super().__init__()
        self.embedding = nn.Embedding(size, DIM, padding_idx=0)
        self.filters = nn.ModuleList([nn.Conv1d(DIM, FILTERS, k) for k in WIDTHS])
        self.head = nn.Linear(FILTERS * len(WIDTHS), 4)
        self.gated = gated
        if gated:
            self.gates = nn.ModuleList([nn.Conv1d(DIM, FILTERS, k) for k in WIDTHS])
            for gate in self.gates:
                # Neutral at initialization because 2 * sigmoid(0) = 1.
                nn.init.zeros_(gate.weight)
                nn.init.zeros_(gate.bias)

    def forward(self, ids):
        x = self.embedding(ids).transpose(1, 2)  # batch, embedding, time
        lengths = (ids != 0).sum(dim=1, keepdim=True)
        pooled = []
        for i, conv in enumerate(self.filters):
            features = F.relu(conv(x))
            if self.gated:
                features = features * (2 * torch.sigmoid(self.gates[i](x)))
            # An n-gram is valid only if all of its tokens precede padding.
            ends = torch.arange(features.shape[2], device=ids.device) + WIDTHS[i]
            valid = ends[None, :] <= lengths
            features = features.masked_fill(~valid[:, None, :], 0.0)
            pooled.append(features.amax(dim=2))
        return self.head(torch.cat(pooled, dim=1))


def make_models(size):
    torch.manual_seed(SEED)
    baseline = MeanEmbedding(size)
    plain = TextCNN(size)
    plain.embedding.load_state_dict(baseline.embedding.state_dict())
    gated = TextCNN(size, gated=True)
    # The two CNNs start with the same embeddings, n-gram filters and head.
    gated.embedding.load_state_dict(plain.embedding.state_dict())
    gated.filters.load_state_dict(plain.filters.state_dict())
    gated.head.load_state_dict(plain.head.state_dict())
    return {"Mean": baseline, "CNN": plain, "Gated CNN": gated}


# 3. Evaluate accuracy and macro-F1 using all four topics.
def metrics(truth, predicted):
    matrix = np.zeros((4, 4), dtype=np.int64)
    np.add.at(matrix, (truth, predicted), 1)
    denom = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = 2 * matrix.diagonal() / np.maximum(denom, 1)
    return 100 * matrix.trace() / matrix.sum(), 100 * f1.mean(), matrix


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    truth, guesses = [], []
    for ids, labels in loader:
        logits = model(ids.to(DEVICE))
        truth.extend(labels.tolist())
        guesses.extend(logits.argmax(1).tolist())
    return metrics(truth, guesses)


def run_study(models, train, val, test):
    val_loader = DataLoader(val, batch_size=BATCH)
    test_loader = DataLoader(test, batch_size=BATCH)
    scores, history, matrices = [], [], []
    for name, model in models.items():
        rng = torch.Generator().manual_seed(SEED)
        loader = DataLoader(train, batch_size=BATCH, shuffle=True, generator=rng)
        model.to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
        count = sum(p.numel() for p in model.parameters())
        print(f"\n{name} | {count:,} parameters")
        best = -1
        for epoch in range(1, EPOCHS + 1):
            model.train()
            loss_sum = 0.0
            for ids, labels in loader:
                ids, labels = ids.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                loss = F.cross_entropy(model(ids), labels)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(labels)
            train_loss = loss_sum / len(train)
            val_acc, _, _ = evaluate(model, val_loader)
            history.append([name, epoch, train_loss, val_acc])
            print(f"Epoch {epoch} | loss {train_loss:.4f} | validation {val_acc:.2f}%")
            if val_acc > best:
                best, selected = val_acc, epoch
                state = deepcopy(model.state_dict())
        model.load_state_dict(state)
        accuracy, macro, matrix = evaluate(model, test_loader)
        scores.append([name, count, selected, best, accuracy, macro])
        matrices.append(matrix)
        print(f"Selected epoch {selected} | test {accuracy:.2f}% | macro-F1 {macro:.2f}%")
    return scores, history, matrices


# 4. Estimate the effect of enabling the gate by comparing retrained variants.
def summarize(scores, history, matrices, names):
    OUTPUT.mkdir(exist_ok=True)
    for filename, header, rows in [
        ("news_scores.csv", ["model", "parameters", "epoch", "val_accuracy_pct",
                             "test_accuracy_pct", "macro_f1_pct"], scores),
        ("news_history.csv", ["model", "epoch", "train_loss", "val_accuracy_pct"], history),
    ]:
        with (OUTPUT / filename).open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
    print(f"CNN minus mean: {scores[1][4] - scores[0][4]:+.2f} accuracy points")
    print(f"Gated minus CNN: {scores[2][4] - scores[1][4]:+.2f} accuracy points, "
          f"{scores[2][5] - scores[1][5]:+.2f} macro-F1 points")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    colors = ["#44617c", "#166c62", "#b14921"]
    for row, color in zip(scores, colors):
        curve = [v[-1] for v in history if v[0] == row[0]]
        axes[0].plot(range(1, EPOCHS + 1), curve, "o-", label=row[0], color=color)
    axes[0].set(xticks=range(1, EPOCHS + 1), xlabel="Epoch",
                ylabel="Accuracy (%)", title="Validation performance")
    axes[0].grid(alpha=0.2)
    axes[0].legend()
    recall = np.stack([100 * m.diagonal() / m.sum(axis=1) for m in matrices])
    axes[1].imshow(recall, cmap="Blues", vmin=50, vmax=100, aspect="auto")
    axes[1].set(xticks=range(4), xticklabels=names, yticks=range(3),
                yticklabels=[s[0] for s in scores], title="Test recall by topic (%)")
    for i in range(3):
        for j in range(4):
            color = "white" if recall[i, j] >= 80 else "#0b2036"
            axes[1].text(j, i, f"{recall[i, j]:.1f}", ha="center", va="center", color=color)
    fig.savefig(OUTPUT / "news_ablation.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def main():
    print("Device:", DEVICE)
    train, val, test, names, size = load_news()
    models = make_models(size)
    scores, history, matrices = run_study(models, train, val, test)
    summarize(scores, history, matrices, names)


if __name__ == "__main__":
    main()
