# Model card · BasicCNN for CIFAR-10

## Purpose

This classifier demonstrates how learned filters and pooling can classify small colour images. It is intended for a classroom experiment. The model card inspected on the Hugging Face Hub describes a separate Vision Transformer. BasicCNN starts with randomly initialized weights.

## Inputs and outputs

The input is a 32 × 32 RGB image. Pixel intensities are scaled from 0–255 to −1–1. The output consists of ten raw class scores. The largest score determines the prediction.

| Index | Class | Index | Class |
|---:|---|---:|---|
| 0 | Airplane | 5 | Dog |
| 1 | Automobile | 6 | Frog |
| 2 | Bird | 7 | Horse |
| 3 | Cat | 8 | Ship |
| 4 | Deer | 9 | Truck |

## Data and method

[UofT CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10) provides 50,000 training images and 10,000 test images. Sampling uses seed 42 and the same number of images from each class.

| Subset | Source | Per class | Total | Use |
|---|---|---:|---:|---|
| Training | Official train split | 1,000 | 10,000 | Learn weights |
| Validation | Separate rows of the train split | 200 | 2,000 | Select an epoch |
| Test | Official test split | 200 | 2,000 | Evaluate once after selection |

Three convolution blocks produce 32, 64 and 128 channels. Each block uses a 3 × 3 kernel, stride 1, padding 1, batch normalization, ReLU and 2 × 2 max-pooling. The final 128 × 4 × 4 tensor is flattened, passed through dropout with probability 0.25, and mapped to ten scores.

The model has 114,186 trainable parameters. It uses cross-entropy loss, Adam, an initial learning rate of 0.001, cosine annealing over eight epochs and a batch size of 128.

## Measured performance

| Metric | CPU run |
|---|---:|
| Selected epoch | 8 |
| Training accuracy in epoch 8 | 81.22% |
| Best validation accuracy | 69.05% |
| Final test accuracy | 68.85% |
| Final test cross-entropy loss | 0.9109 |

The [confusion matrix](results/confusion_matrix.csv) uses the class order above for both axes. Rows are actual labels and columns are predictions. Each row sums to 200. The diagonal sums to 1,377.

## Limitations

The 12.17 percentage point gap between training and validation accuracy suggests some overfitting. A single balanced subset cannot establish performance on images from other sources. The network always picks one of the ten classes, even for an object outside those classes. It is unsuitable for real-world decisions.

The recorded run used Python 3.12, PyTorch 2.8.0 (CPU), NumPy 2.3.5, Matplotlib 3.10.8, Datasets 5.2.0, huggingface_hub 2.8.0 and Pillow 13.0.0. The repository includes the training code and measured outputs. Rerun the program to train a fresh model.
