# Deep Learning Lab_1BF24AI035

**Aryan Jaiswal** · Continuous evaluation

| Program | Python | Notebook with outputs | Results |
|---|---|---|---|
| 1 · NumPy filters and a basic CNN | [cnn_part1.py](cnn_part1.py) | [cnn_part1.ipynb](cnn_part1.ipynb) | [Model card](MODEL_CARD.md) |
| 2 · CIFAR-10 with torchvision, residual CNNs and Grad-CAM | [cnn_part2.py](cnn_part2.py) | [cnn_part2.ipynb](cnn_part2.ipynb) | [Model comparison](results/part2_scores.csv) |
| 3A · Text classification and gate ablation | [part3a_ag_news.py](part3a_ag_news.py) | [part3a_ag_news.ipynb](part3a_ag_news.ipynb) | [AG News scores](results/news_scores.csv) |
| 3B · NumPy RNN and spoken digits | [part3b_spoken_digits.py](part3b_spoken_digits.py) | [part3b_spoken_digits.ipynb](part3b_spoken_digits.ipynb) | [Gradient check](results/rnn_gradients.csv) |

## Run the programs

### Google Colab

Upload any notebook from the table to [Colab](https://colab.research.google.com/) and choose **Runtime → Run all**. For Parts 1, 2 and 3A, a GPU is recommended. Part 3B runs on the CPU. Each notebook is self-contained and includes the outputs from a completed run.

### Local Python

Use Python 3.10 or later. From the repository folder, run these commands on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the command for the chosen exercise.

| Exercise | Command |
|---|---|
| 1 | `python cnn_part1.py` |
| 2 | `python cnn_part2.py` |
| 3A | `python part3a_ag_news.py` |
| 3B | `python part3b_spoken_digits.py` |

The first run needs internet access for the data and pretrained weights. Close each plot window to continue if a local window opens. Figures and tables are stored in [results](results). Run `python -m unittest -v` for 19 offline checks.

Parts 1 and 2 each use a balanced CIFAR-10 subset of 10,000 training, 2,000 validation and 2,000 test images. The programs choose checkpoints by validation accuracy and keep the test examples out of training.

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

## Part 2 · CIFAR-10 with torchvision, residual CNNs and Grad-CAM

[Python program](cnn_part2.py) · [Notebook with outputs](cnn_part2.ipynb) · [Test cases](test_cnn_part2.py)

### CIFAR-10 data

[Load CIFAR-10 with torchvision](cnn_part2.py#L36-L42) · [Select balanced subsets](cnn_part2.py#L58-L86) · [Train the four models](cnn_part2.py#L377-L395)

Q2 uses `torchvision.datasets.CIFAR10`. Each class contributes 1,000 training images and 200 validation images from the official training split, plus 200 images from the test split. ImageNet supplies the pretrained MobileNetV3 weights. Both comparisons use CIFAR-10 for training, validation and testing.

For Q2 alone, install `python -m pip install torch torchvision numpy matplotlib pillow` and run `python cnn_part2.py`.

Part 1 implements [convolution and pooling in NumPy](cnn_part1.py#L86-L115) and trains a [basic CNN](cnn_part1.py#L156-L180). Part 2 tests [identity shortcuts](cnn_part2.py#L134-L171) and [two ways to train MobileNetV3 Small](cnn_part2.py#L175-L202). The seven CIFAR-10 photos below are unique to the Part 2 figures.

### Training design

Both experiments use random training crops with four pixels of reflection padding and a 50% chance of horizontal flipping. Validation and test images receive no random transformations. Each pair starts with identical weights and uses the same batch order and augmentation draws.

![Horizontal flips and random crops on a bird and a red truck](results/augmentation.png)

**Experiment A · Skip connections**

The two CNNs each use eight convolutional layers with batch normalization. In a plain block, the output is `ReLU(F(x))`. A residual block computes `ReLU(F(x) + x)`. All shortcut shapes match, so the extra path adds zero trainable parameters. Both models train for five epochs at 32 × 32 resolution.

**Experiment B · Transfer learning**

MobileNetV3 Small starts with ImageNet weights and a new ten-class linear classifier. Frozen feature extraction updates only that classifier. Partial fine-tuning also updates the last two feature modules at one tenth of the head's initial learning rate. The frozen layers stay in evaluation mode to preserve batch-normalization statistics. Both models train for four epochs with ImageNet normalization and 128 × 128 inputs to limit CPU work.

### Measured results

| Model | Trainable parameters | Selected epoch | Validation | Test |
|---|---:|---:|---:|---:|
| Plain | 105,442 | 5 | 62.50% | 61.05% |
| Residual | 105,442 | 5 | 62.55% | 61.50% |
| Frozen | 5,770 | 4 | 82.20% | 78.50% |
| Partial | 356,314 | 3 | 86.30% | 83.75% |

Adding residual connections increased test accuracy by **0.45 percentage points**. Unfreezing the final two MobileNet modules increased test accuracy by **5.25 percentage points**. Compare each pair separately because the two experiments use different starting weights, input sizes and training budgets. These are single runs with seed 42.

![Test accuracy of each pair of models on 2,000 CIFAR-10 images](results/part2_comparison.png)

[Epoch history](results/part2_history.csv) · [Final metrics](results/part2_scores.csv)

### What the networks respond to

The airplane’s outline is visible in the 32 × 32 maps after the first ReLU. Block 1 preserves its diagonal shape at 16 × 16. Block 3 produces broader patches at 8 × 8. Each column shows the three channels with the greatest spatial variation at that depth.

![Airplane feature maps at three depths in the residual CNN](results/feature_maps.png)

[Grad-CAM](cnn_part2.py#L329-L374) weights the final feature maps by the average gradient of the predicted class score, then retains the positive responses. The first column shows the true class. Each of the other four columns explains a model’s prediction for the same image. A red × marks a mistake.

![Grad-CAM for four models on a cat, ship, deer and bird](results/grad_cam.png)

The frozen model labelled the cat as a dog. Partial fine-tuning gave the correct label for this image. In the deer row, the plain CNN predicted deer and the residual CNN predicted bird. The residual model’s small overall advantage still leaves individual cases where the plain model succeeds and the residual model fails.

Each overlay has its own scale, so brightness cannot be read as confidence. The two CNNs produce 8 × 8 maps and MobileNet produces 4 × 4 maps before upsampling.

The reference run used Python 3.12, PyTorch 2.8.0 (CPU) and torchvision 0.23.0.

## Part 3A · AG News text classification

[Python program](part3a_ag_news.py) · [Notebook with outputs](part3a_ag_news.ipynb) · [Training history](results/news_history.csv)

The goal is to measure whether short phrases and a learned gate help classify a news article as World, Sports, Business or Sci/Tech. The vocabulary contains 20,000 entries fitted only on the 112,000 training articles. The experiment reserves 8,000 articles for validation and uses all 7,600 official test articles. Each model sees the first 64 tokens with right padding excluded from pooling.

The mean baseline averages word vectors. The multi-kernel CNN has 32 filters at each width of 3, 4 and 5 words. Global max-pooling supplies 96 features to its classifier.

### Extension and ablation

A second convolution predicts a gate for every window and channel. The multiplier `2 × sigmoid(g)` starts at one because the gate weights and biases are zero. It can later suppress or amplify each response. The control CNN removes the gating branch. Both CNNs start with the same embeddings, feature filters and classifier. They train separately with identical minibatch order and the same four-epoch budget.

| Model | Parameters | Selected epoch | Test accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| Mean embedding | 960,196 | 3 | 91.64% | 91.63% |
| Multi-kernel CNN | 978,916 | 2 | 89.87% | 89.86% |
| Gated CNN | 997,444 | 4 | 89.83% | 89.82% |

**The gate produced no overall improvement in this run.** The gated CNN classified 6,827 articles correctly, three fewer than the ordinary CNN. The difference was −0.04 percentage points. Recall rose for Business and fell for World. The mean embedding had the highest overall accuracy. One seed is insufficient to establish a consistent advantage for any approach.

![Validation accuracy and test recall by news topic](results/news_ablation.png)

## Part 3B · Backpropagation through time and spoken digits

[Python program](part3b_spoken_digits.py) · [Notebook with outputs](part3b_spoken_digits.ipynb) · [Part 3 tests](test_part3.py)

### Prepared speech sequences

The first run downloads FSDD v1.0.10 and prepares `data/fsdd_v1_0_10_mfcc.npz`. Subsequent runs reuse it. The archive stores 13 mel-frequency cepstral coefficients per frame, variable sequence lengths and labels. Each 25 ms window advances by 10 ms. Normalization uses training frames only.

| Repetitions per speaker and digit | Split | Examples |
|---|---|---:|
| 10–49 | Training | 2,400 |
| 5–9 | Validation | 300 |
| 0–4 | Official test | 300 |

### RNN and gradient verification

The NumPy RNN computes `h[t] = tanh(x[t] @ Wx + h[t−1] @ Wh + bh)` with 64 hidden units. A mask excludes padding. The mean of the valid states feeds a ten-class softmax. Backpropagation through time adds the direct gradient from the classifier to the gradient coming through the next state. It accumulates gradients for the shared weights at each step.

Central differences verified all 47 scalar parameters of a small double-precision model with two unequal sequence lengths. The largest per-tensor relative L2 error was **9.47 × 10⁻¹¹**. The tolerance was 10⁻⁶. [Gradient results](results/rnn_gradients.csv) · [Training history](results/rnn_history.csv)

### Hidden-state evolution and performance

The figure follows a recording of the digit seven across 62 frames. The top panel shows the MFCCs, the middle panel shows 64 hidden activations, and the bottom panel tracks three units that change strongly over time.

![MFCCs and changing hidden activations for a spoken seven](results/hidden_states.png)

Epoch 19 achieved 94.67% validation accuracy. The selected model correctly classified **289 of 300 recordings (96.33%)**. Five of the eleven errors were eights classified as sixes. All six speakers occur in every split. This result measures recognition of new recordings from familiar speakers.

![Test confusion matrix for spoken digits](results/digits_confusion.png)

**Data credit.** [Free Spoken Digit Dataset v1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10) by Zohar Jackson and contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The program transforms the audio into MFCC sequences. Those derived data retain the same licence.

## References

- [CIFAR-10 dataset on the Hugging Face Hub](https://huggingface.co/datasets/uoft-cs/cifar10)
- [Example Vision Transformer model card](https://huggingface.co/aaraki/vit-base-patch16-224-in21k-finetuned-cifar10)
- [Hugging Face model cards](https://huggingface.co/docs/huggingface_hub/en/how-to-model-cards)
- [PyTorch Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) and [MaxPool2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html)
- [He et al. · Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [MobileNetV3 Small weights and preprocessing](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)
- [Selvaraju et al. · Grad-CAM](https://arxiv.org/abs/1610.02391)
- [AG News on the Hugging Face Hub](https://huggingface.co/datasets/fancyzhx/ag_news)
- [Kim · Convolutional Neural Networks for Sentence Classification](https://arxiv.org/abs/1408.5882)
- [Dauphin et al. · Language Modeling with Gated Convolutional Networks](https://arxiv.org/abs/1612.08083)
