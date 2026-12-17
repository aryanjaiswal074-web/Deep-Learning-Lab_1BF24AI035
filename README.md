# Deep Learning Lab_1BF24AI035

**Aryan Jaiswal** · Continuous evaluation

| Program | Python | Notebook with outputs | Results |
|---|---|---|---|
| 1 · NumPy filters and a basic CNN | [cnn_part1.py](cnn_part1.py) | [cnn_part1.ipynb](cnn_part1.ipynb) | [Model card](MODEL_CARD.md) |
| 2 · Residual CNNs, transfer learning and Grad-CAM | [cnn_part2.py](cnn_part2.py) | [cnn_part2.ipynb](cnn_part2.ipynb) | [Model comparison](results/part2_scores.csv) |

## Running either program

### Google Colab

Upload the notebook for the chosen part to [Colab](https://colab.research.google.com/). Select **Runtime → Change runtime type → GPU** if available, then choose **Runtime → Run all**. Each notebook contains its own code and uses Colab's installed PyTorch and torchvision.

### Local Python

Use Python 3.10 or later. From the repository folder, run these commands on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run `python cnn_part1.py` for the first program or `python cnn_part2.py` for the second. Both use CUDA when available and run on the CPU otherwise. The first run needs internet access for the dataset, model card and pretrained weights. If a plot opens in a separate window, close it to continue. Outputs go in `results/`.

Run `python -m unittest -v` for 11 offline checks, including PyTorch parity, residual addition, frozen batch normalization and class-specific heatmaps.

Both programs use the same balanced CIFAR-10 subset. There are 10,000 training images, 2,000 validation images and 2,000 test images. Test results are reported after selecting each model by validation accuracy.

## Part 1 · From image filters to CIFAR-10 classification

[Python program](cnn_part1.py) · [Notebook with outputs](cnn_part1.ipynb) · [CNN model card](MODEL_CARD.md)

This experiment reads a model card from the Hugging Face Hub, loads CIFAR-10, implements convolution and max-pooling with NumPy, and trains a small PyTorch CNN from scratch.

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

## Part 2 · Residual CNNs, transfer learning and Grad-CAM

[Python program](cnn_part2.py) · [Notebook with outputs](cnn_part2.ipynb) · [Test cases](test_cnn_part2.py)

### Training design

Both experiments use random training crops with four pixels of reflection padding and a 50% chance of horizontal flipping. Validation and test images receive no random transformations. Each pair starts with identical weights and uses the same batch order and augmentation draws.

![One training image and three augmented views](results/augmentation.png)

**Experiment A · Skip connections**

The two CNNs each use eight convolutional layers with batch normalization. In a plain block, the output is `ReLU(F(x))`. A residual block computes `ReLU(F(x) + x)`. All shortcut shapes match, so the extra path adds zero trainable parameters. Both models train for five epochs at 32 × 32 resolution.

**Experiment B · Transfer learning**

MobileNetV3 Small starts with ImageNet weights and a new ten-class linear classifier. Frozen feature extraction updates only that classifier. Partial fine-tuning also updates the last two feature modules at one tenth of the head's initial learning rate. The frozen layers stay in evaluation mode to preserve batch-normalization statistics. Both models train for four epochs with ImageNet normalization and 128 × 128 inputs to limit CPU work.

### Measured results

| Model | Trainable parameters | Selected epoch | Validation | Test |
|---|---:|---:|---:|---:|
| Plain | 105,442 | 5 | 60.10% | 61.70% |
| Residual | 105,442 | 5 | 62.50% | 63.25% |
| Frozen | 5,770 | 4 | 80.05% | 79.80% |
| Partial | 356,314 | 4 | 83.35% | 83.70% |

Adding residual connections increased test accuracy by **1.55 percentage points**. Unfreezing the final two MobileNet modules increased test accuracy by **3.90 percentage points**. Compare each pair separately because the two experiments use different starting weights, input sizes and training budgets. These are single runs with seed 42.

![Validation accuracy by epoch for the two controlled comparisons](results/part2_comparison.png)

The circles identify the selected epochs. [Epoch history](results/part2_history.csv) · [Final metrics](results/part2_scores.csv)

### What the networks respond to

The first row shows early 32 × 32 feature maps. Some reproduce the outline of the truck. The final 8 × 8 maps respond more broadly near the front of the vehicle. Each row displays the four channels with greatest spatial variation.

![Early and late feature maps of a truck](results/feature_maps.png)

Grad-CAM averages the gradients of the predicted class score across each final feature map, weights the maps by those averages and keeps positive responses. The first column shows test images. The other columns explain each model's own prediction.

![Predicted-class explanations for the residual and transfer models](results/grad_cam.png)

The three models all predict “horse” in the last row. The frozen model also highlights the ground, while the partially fine-tuned model concentrates more on the horse’s head. This example shows how two correct predictions can rely on different image regions.

The overlay is a coarse indication of supporting regions. Each panel has its own scale, so brightness cannot be read as confidence. The rendered maps start from 8 × 8 locations in the residual CNN and 4 × 4 locations in MobileNet.

The reference run used Python 3.12, PyTorch 2.8.0 (CPU) and torchvision 0.23.0.

## References

- [CIFAR-10 dataset on the Hugging Face Hub](https://huggingface.co/datasets/uoft-cs/cifar10)
- [Example Vision Transformer model card](https://huggingface.co/aaraki/vit-base-patch16-224-in21k-finetuned-cifar10)
- [Hugging Face model cards](https://huggingface.co/docs/huggingface_hub/en/how-to-model-cards)
- [PyTorch Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) and [MaxPool2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html)
- [He et al. · Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [MobileNetV3 Small weights and preprocessing](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)
- [Selvaraju et al. · Grad-CAM](https://arxiv.org/abs/1610.02391)
