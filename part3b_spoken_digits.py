"""Deep Learning Lab | 1BF24AI035 | Part 3B: NumPy RNN and BPTT on spoken digits."""

import csv
import io
import wave
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

SEED = 42
HIDDEN, BATCH, EPOCHS = 64, 64, 20
OUTPUT = Path("results")
CACHE = Path("data/fsdd_v1_0_10_mfcc.npz")
FSDD = "https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/refs/tags/v1.0.10"


# 1. Prepare 13 mel-frequency cepstral coefficients per 25 ms speech frame.
def mfcc(signal, sample_rate=8000):
    length, hop, fft_size, bands = 200, 80, 256, 26
    # Pre-emphasis and overlapping Hamming windows.
    x = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])
    x = np.pad(x, (0, max(0, length - len(x))))
    frames = np.lib.stride_tricks.sliding_window_view(x, length)[::hop]
    spectrum = np.fft.rfft(frames * np.hamming(length), n=fft_size)
    power = np.abs(spectrum) ** 2 / fft_size

    # Triangular filters spaced uniformly on the mel scale.
    mel_max = 2595 * np.log10(1 + sample_rate / 1400)
    edges = 700 * (10 ** (np.linspace(0, mel_max, bands + 2) / 2595) - 1)
    left, middle, right = edges[:-2], edges[1:-1], edges[2:]
    freq = np.fft.rfftfreq(fft_size, 1 / sample_rate)[:, None]
    up = (freq - left) / (middle - left)
    down = (right - freq) / (right - middle)
    filters = np.maximum(0, np.minimum(up, down))
    log_power = np.log(np.maximum(power @ filters, 1e-10))

    # Orthonormal type-II discrete cosine transform, coefficients 0 to 12.
    n = np.arange(bands)[:, None] + 0.5
    basis = np.sqrt(2 / bands) * np.cos(np.pi * n * np.arange(13) / bands)
    basis[:, 0] /= np.sqrt(2)
    return (log_power @ basis).astype(np.float32)


def prepare_mfcc(path=CACHE):
    if path.exists():
        return
    print("Preparing MFCC sequences from FSDD v1.0.10 ...")
    sequences, labels, repeats, files = [], [], [], []
    with urlopen(FSDD, timeout=120) as response:
        payload = io.BytesIO(response.read())
    with ZipFile(payload) as archive:
        for name in sorted(archive.namelist()):
            if "/recordings/" not in name or not name.endswith(".wav"):
                continue
            digit, speaker, number = Path(name).stem.split("_")
            with wave.open(io.BytesIO(archive.read(name)), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (8000, 1, 2):
                    raise ValueError("Expected mono, 8 kHz, 16-bit PCM recordings.")
                samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
            sequences.append(mfcc(samples.astype(np.float32) / 32768))
            labels.append(int(digit))
            repeats.append(int(number))
            files.append(Path(name).name)

    assert len(sequences) == 3000
    lengths = np.array([len(seq) for seq in sequences])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, frames=np.vstack(sequences), lengths=lengths,
                        digits=labels, repeats=repeats, files=files)


# 2. Retain the official test indices and fit normalization on training frames.
def load_prepared(path=CACHE):
    with np.load(path, allow_pickle=False) as data:
        frames, lengths = data["frames"], data["lengths"]
        labels, repeat = data["digits"], data["repeats"]
    assert lengths.sum() == len(frames) and np.all(lengths > 0)
    train, val, test = repeat >= 10, (repeat >= 5) & (repeat < 10), repeat < 5
    fit_frames = frames[np.repeat(train, lengths)]
    mean = fit_frames.mean(axis=0, dtype=np.float64)
    std = fit_frames.std(axis=0, dtype=np.float64).clip(min=1e-6)
    normalized = ((frames - mean) / std).astype(np.float32)
    padded = np.zeros((len(labels), lengths.max(), 13), dtype=np.float32)
    start = 0
    for i, size in enumerate(lengths):
        padded[i, :size] = normalized[start:start + size]
        start += size
    print("Sequences:", len(labels), "| MFCCs per frame: 13")
    print("Frame range:", lengths.min(), "to", lengths.max())
    print("Train / validation / test:", train.sum(), val.sum(), test.sum())
    return tuple((padded[m], lengths[m], labels[m]) for m in (train, val, test))


# 3. A vanilla recurrent cell and a mean over the valid hidden states.
def initialize(inputs, hidden, classes, dtype=np.float32):
    rng = np.random.default_rng(SEED)
    q, _ = np.linalg.qr(rng.normal(size=(hidden, hidden)))
    params = {
        "Wx": rng.normal(size=(inputs, hidden)) / np.sqrt(inputs),
        "Wh": 0.9 * q,
        "bh": np.zeros(hidden),
        "Wy": rng.normal(size=(hidden, classes)) / np.sqrt(hidden),
        "by": np.zeros(classes),
    }
    return {key: value.astype(dtype) for key, value in params.items()}


def forward(p, x, lengths):
    batch, steps, _ = x.shape
    h = np.zeros((steps + 1, batch, p["Wh"].shape[0]), dtype=p["Wx"].dtype)
    projected = x @ p["Wx"] + p["bh"]
    for t in range(steps):
        valid = (t < lengths)[:, None]
        h[t + 1] = np.tanh(projected[:, t] + h[t] @ p["Wh"]) * valid

    pooled = h[1:].sum(axis=0) / lengths[:, None].astype(h.dtype)
    logits = pooled @ p["Wy"] + p["by"]
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs, h, pooled


def cross_entropy(probs, y):
    return -np.log(probs[np.arange(len(y)), y].clip(min=1e-30)).mean()


# 4. Backpropagation through time accumulates contributions from every frame.
def loss_and_gradients(p, x, lengths, y):
    probs, h, pooled = forward(p, x, lengths)
    loss = cross_entropy(probs, y)
    dz = probs.copy()
    dz[np.arange(len(y)), y] -= 1
    dz /= len(y)
    g = {key: np.zeros_like(value) for key, value in p.items()}
    g["Wy"] = pooled.T @ dz
    g["by"] = dz.sum(axis=0)
    direct = (dz @ p["Wy"].T) / lengths[:, None].astype(h.dtype)
    future = np.zeros_like(direct)
    for t in reversed(range(x.shape[1])):
        valid = (t < lengths)[:, None]
        da = (direct + future) * (1 - h[t + 1] ** 2) * valid
        g["Wx"] += x[:, t].T @ da
        g["Wh"] += h[t].T @ da
        g["bh"] += da.sum(axis=0)
        future = da @ p["Wh"].T
    return loss, g


# 5. Check every parameter of a small, double-precision RNN by central differences.
def gradient_check():
    p = initialize(3, 4, 3, dtype=np.float64)
    x = np.random.default_rng(SEED).normal(size=(2, 5, 3))
    lengths, y = np.array([5, 3]), np.array([1, 2])
    _, analytic = loss_and_gradients(p, x, lengths, y)
    eps = 1e-5
    checks = []
    for key, param in p.items():
        numeric = np.zeros_like(param)
        for index in np.ndindex(param.shape):
            original = param[index]
            param[index] = original + eps
            plus = cross_entropy(forward(p, x, lengths)[0], y)
            param[index] = original - eps
            minus = cross_entropy(forward(p, x, lengths)[0], y)
            param[index] = original
            numeric[index] = (plus - minus) / (2 * eps)
        delta = numeric - analytic[key]
        scale = np.linalg.norm(numeric) + np.linalg.norm(analytic[key])
        relative = np.linalg.norm(delta) / max(scale, 1e-12)
        checks.append([key, param.size, relative, np.abs(delta).max()])
        print(f"{key}: {param.size} entries | relative L2 error {relative:.3e}")
        assert relative < 1e-6, f"Check failed for {key}"
    print("All", sum(row[1] for row in checks), "scalar derivatives passed.")
    return checks


# 6. Train with clipped gradients and an Adam update written in NumPy.
def evaluate(p, dataset):
    x, lengths, y = dataset
    prediction = np.empty_like(y)
    for start in range(0, len(y), BATCH):
        ids = slice(start, start + BATCH)
        lens = lengths[ids]
        probs, _, _ = forward(p, x[ids, :lens.max()], lens)
        prediction[ids] = probs.argmax(axis=1)
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (y, prediction), 1)
    return 100 * np.mean(prediction == y), matrix


def train_rnn(train, val):
    x, lengths, y = train
    p = initialize(x.shape[-1], HIDDEN, 10)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(w) for k, w in p.items()}
    rng = np.random.default_rng(SEED)
    history, step, best = [], 0, -1
    for epoch in range(1, EPOCHS + 1):
        # Group similar durations to avoid computing long stretches of padding.
        order = np.argsort(lengths + rng.uniform(0, 10, len(y)))
        batches = [order[i:i + BATCH] for i in range(0, len(y), BATCH)]
        rng.shuffle(batches)
        total = 0.0
        for ids in batches:
            lens = lengths[ids]
            loss, grads = loss_and_gradients(p, x[ids, :lens.max()], lens, y[ids])
            total += loss * len(ids)
            norm = np.sqrt(sum(np.sum(g * g) for g in grads.values()))
            step += 1
            for key in p:
                g = grads[key] * min(1.0, 5.0 / (norm + 1e-8))
                m[key] = 0.9 * m[key] + 0.1 * g
                v[key] = 0.999 * v[key] + 0.001 * g * g
                m_hat = m[key] / (1 - 0.9 ** step)
                v_hat = v[key] / (1 - 0.999 ** step)
                p[key] -= 0.004 * m_hat / (np.sqrt(v_hat) + 1e-8)

        accuracy, _ = evaluate(p, val)
        history.append([epoch, total / len(y), accuracy])
        print(f"Epoch {epoch:2d} | loss {total / len(y):.4f} | validation {accuracy:.2f}%")
        if accuracy > best:
            best, selected = accuracy, epoch
            best_params = {k: w.copy() for k, w in p.items()}
    print(f"Selected epoch {selected} with {best:.2f}% validation accuracy")
    return best_params, history


# 7. Score held-out recordings and visualize the hidden state over time.
def report(p, test, history, checks):
    OUTPUT.mkdir(exist_ok=True)
    accuracy, matrix = evaluate(p, test)
    print(f"Spoken digit test accuracy: {accuracy:.2f}% ({matrix.trace()}/{matrix.sum()})")
    for filename, header, rows in [
        ("rnn_gradients.csv", ["parameter", "entries", "relative_l2", "max_abs"], checks),
        ("rnn_history.csv", ["epoch", "train_loss", "validation_pct"], history),
        ("digits_confusion.csv", list(range(10)), matrix),
    ]:
        with (OUTPUT / filename).open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(6, 5.2), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit",
           ylabel="True digit", title=f"Spoken digits  /  {accuracy:.2f}% test accuracy")
    for i, j in zip(*np.nonzero(matrix)):
        color = "white" if matrix[i, j] > matrix.max() / 2 else "#173558"
        ax.text(j, i, matrix[i, j], color=color, ha="center", va="center")
    fig.savefig(OUTPUT / "digits_confusion.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    x, lengths, labels = test
    i = np.flatnonzero(labels == 7)[0]
    n = lengths[i]
    probs, h, _ = forward(p, x[i:i + 1, :n], lengths[i:i + 1])
    states = h[1:, 0]
    title = f"True digit {labels[i]}  /  predicted {probs.argmax()}  /  {n} frames"
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), layout="constrained", sharex=True)
    fig.suptitle(title)
    for ax, values, label, limits in [
        (axes[0], x[i, :n].T, "Normalized MFCCs", (-3, 3)),
        (axes[1], states.T, "Hidden units", (-1, 1)),
    ]:
        layer = ax.imshow(values, cmap="RdBu_r", aspect="auto", origin="lower",
                          interpolation="nearest", vmin=limits[0], vmax=limits[1])
        ax.set_ylabel(label)
        fig.colorbar(layer, ax=ax, pad=0.02)
    for unit in np.argsort(states.std(axis=0))[-3:]:
        axes[2].plot(states[:, unit], label=f"Unit {unit}")
    axes[2].set(xlabel="Frame index (10 ms between starts)", ylabel="Activation", ylim=(-1.1, 1.1))
    axes[2].legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    axes[2].grid(alpha=0.2)
    fig.savefig(OUTPUT / "hidden_states.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def main():
    checks = gradient_check()
    prepare_mfcc()
    train, val, test = load_prepared()
    params, history = train_rnn(train, val)
    report(params, test, history, checks)


if __name__ == "__main__":
    main()
