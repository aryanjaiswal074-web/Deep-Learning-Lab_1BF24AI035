# Deep Learning Lab_1BF24AI035

**Aryan Jaiswal** · Continuous evaluation

## Part 1 · From image filters to CIFAR-10 classification

[Python program](cnn_part1.py) · [Notebook with outputs](cnn_part1.ipynb) · [CNN model card](MODEL_CARD.md)

This experiment reads a model card from the Hugging Face Hub, loads CIFAR-10, implements convolution and max-pooling with NumPy, and trains a small PyTorch CNN from scratch.

### Run in Google Colab

Upload `cnn_part1.ipynb` to [Colab](https://colab.research.google.com/). Select **Runtime → Change runtime type → GPU** if available, then **Runtime → Run all**. The first cell installs the additional packages and keeps Colab's PyTorch installation. The notebook runs independently of the other files.

### Run locally

Use Python 3.10 or later. From this folder, run the following commands on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python cnn_part1.py
```

The first run needs internet access to download the model card and data. The program uses CUDA when available and otherwise runs on the CPU. If a plot opens in a separate window, close it to continue. The program writes figures and tables to `results/`.

Run `python -m unittest -v` for six offline checks, including numerical comparisons with PyTorch.

### What changes when the filter moves?

For an input length N, kernel size K, stride S and padding P on each side, the output length is `floor((N + 2P − K) / S) + 1`. The first row below is the reference for the next three.

| Mean filter | Stride | Padding | Output | Observation |
|---|---:|---:|---:|---|
| 3 × 3 | 1 | 0 | 30 × 30 | A complete window fits in 30 positions per axis. |
| 5 × 5 | 1 | 0 | 28 × 28 | A larger window averages more pixels. |
| 3 × 3 | 2 | 0 | 15 × 15 | Moving two pixels at a time skips alternate starts. |
| 3 × 3 | 1 | 1 | 32 × 32 | A one-pixel border preserves the original size. |

![Mean filters, Sobel edges and max-pooling on one training image](results/filters.png)

The final two panels show the absolute Sobel response and its pooled version. Each 2 × 2 pool keeps its strongest response. With stride 2, the map shrinks from 32 × 32 to 16 × 16.

### Classification results

The eight-epoch CPU run selected epoch 8 at **69.05% validation accuracy**. The selected model classified **1,377 of 2,000 test images correctly (68.85%)**. These results apply to the specified subsets. Different hardware and library versions can change the result.

![Training and validation loss and accuracy over eight epochs](results/learning_curves.png)

The network recognized 169 of 200 ships. It predicted “cat” for 41 dogs and “dog” for 39 cats. The examples below show the first test image in each class, including mistakes.

![Ten test images with actual and predicted labels](results/predictions.png)

[Epoch metrics](results/history.csv) · [Confusion matrix](results/confusion_matrix.csv) · [Test cases](test_cnn_part1.py)

### References

- [CIFAR-10 dataset on the Hugging Face Hub](https://huggingface.co/datasets/uoft-cs/cifar10)
- [Example Vision Transformer model card](https://huggingface.co/aaraki/vit-base-patch16-224-in21k-finetuned-cifar10)
- [Hugging Face model cards](https://huggingface.co/docs/huggingface_hub/en/how-to-model-cards)
- [PyTorch Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) and [MaxPool2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html)
