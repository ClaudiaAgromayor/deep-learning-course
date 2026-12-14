# 4. Convolutional networks

The network for images. A small filter slides over the image and reuses the same weights everywhere, so it finds a pattern wherever it appears.

**Code:** [convolution_from_scratch.py](convolution_from_scratch.py) · [digits_cnn.py](digits_cnn.py) · [eurosat_cnn.py](eurosat_cnn.py)

## Images as tensors

A grey image is an `H × W` grid of numbers from 0 to 255, and a colour image stacks three. PyTorch stores a batch as `(N, C, H, W)`.

![A grey image, a colour image and a batch of images](images/image-tensors.svg)

NumPy and PIL use `(H, W, C)`, so use `.permute(2, 0, 1)` or `ToTensor()`, which also divides by 255. A grey batch `(N, H, W)` needs `.unsqueeze(1)`. TensorFlow uses `(N, H, W, C)`.

| Source | Code |
|---|---|
| Built-in dataset | `datasets.CIFAR10(root, train=True, download=True, transform=ToTensor())` |
| One file | `cv.imread(path)[:, :, ::-1]` (OpenCV reads BGR) |
| One folder per class | `datasets.ImageFolder(root, transform=...)` |
| NumPy array | `torch.tensor(X, dtype=torch.float32).unsqueeze(1)` |

| Dataset | Content |
|---|---|
| MNIST, Fashion-MNIST | 28×28 grey, 10 classes |
| CIFAR-10 / 100 | 32×32 colour, 10 or 100 classes |
| ImageNet | over 14 million labelled images |
| COCO | detection and segmentation masks |

## Why not a dense layer

![A dense layer needs millions of weights, a convolution needs a handful](images/dense-vs-conv.svg)

| Idea | Meaning |
|---|---|
| Local receptive field | each output looks at a small patch |
| Weight sharing | the same filter is used at every position |
| Sparse connectivity | far fewer parameters |
| Hierarchy | edges → textures → parts → objects |

The idea comes from Hubel and Wiesel, who found cells in the cat visual cortex that react to edges in a small area. CNNs also work on video, 3D volumes and spectrograms.

### What CNNs are used for

| Task | Output | Models |
|---|---|---|
| Classification | one label per image | AlexNet, VGG, ResNet, EfficientNet |
| Object detection | a box and label per object | YOLO, SSD, Faster R-CNN, DETR |
| Semantic segmentation | a class per pixel | U-Net, DeepLab |
| Instance segmentation | a separate mask per object | Mask R-CNN |
| Face recognition | identity | DeepFace, FaceNet, ArcFace |
| OCR | text | CRNN, TrOCR |
| Image generation | new images | StyleGAN, BigGAN, CycleGAN, diffusion |
| Image + language | captions, matching | Show and Tell, CLIP, VisualBERT |

Medical imaging and autonomous vehicles use several of these.

## Architecture

A classic CNN has a **feature extractor** (Conv → ReLU → Pool blocks) and a **classifier** (flatten and dense layers). Along the extractor, height and width shrink while channels grow.

## Convolution

A kernel is a `k × k` grid of weights: multiply it with a patch and add. A **filter** has one kernel per input channel plus a bias, and produces one **feature map**.

![One filter has a kernel for every input channel and produces one map](images/filter.svg)

| Term | In `nn.Conv2d(C_in, C_out, k)` |
|---|---|
| Kernel | one `k × k` slice of `weight` |
| Filter | `weight[j]`, shape `(C_in, k, k)` |
| Feature map | `out[:, j]`, shape `(N, H_out, W_out)` |
| Layer | `weight (C_out, C_in, k, k)`, `bias (C_out,)` |

![A vertical edge kernel slides over an image](images/edge-kernel.svg)

| Kernel | Weights | Effect |
|---|---|---|
| Horizontal edge | `[[-1,-1,-1],[0,0,0],[1,1,1]]` | finds horizontal boundaries |
| Vertical edge | `[[-1,0,1]] × 3` | finds vertical strokes |
| Sharpen | `[[0,-1,0],[-1,5,-1],[0,-1,0]]` | enhances detail |
| Blur | `ones(3, 3) / 9` | removes noise |
| Gabor | sinusoid × Gaussian | oriented edges and textures |

A CNN learns its own kernels from random weights, and the early ones end up looking like these.

By hand, input `[[1,2,0],[0,1,3],[2,1,1]]` with kernel `[[1,0],[0,-1]]` gives `[[0,-1],[-1,0]]`. PyTorch does not flip the kernel, so strictly it computes a cross-correlation.

### Stride, padding and output size

Stride is how far the kernel moves; padding adds a border.

![Padding adds a border of zeros and stride sets the jump of the filter](images/stride-padding.svg)

$$H_{out} = \left\lfloor \frac{H_{in} + 2p - k}{s} \right\rfloor + 1$$

Floor first, then add 1, and compute height and width separately. With odd `k` and stride 1, `p = (k − 1) / 2` keeps the size (`padding='same'` only works with stride 1).

| Input | k | s | p | Output |
|---|---|---|---|---|
| 6×6 | 3 | 1 | 0 | 4×4 |
| 224×224 | 3 | 1 | 1 | 224×224 |
| 28×28 | 3 | 1 | 0 | 26×26 |
| 64×64 | 5 | 2 | 1 | 31×31 |
| 32×32 | 5 | 2 | 0 | 14×14 |

| Padding | Border | PyTorch |
|---|---|---|
| Valid | none, the map shrinks by `k − 1` | `padding=0` |
| Zeros | zeros | `padding=1` |
| Replicate / reflect / circular | nearest value / mirror / wrap around | `padding_mode=...` |
| Asymmetric | different per side | `F.pad(x, (left, right, top, bottom))` |

### Parameters

$$\text{params} = (k \cdot k \cdot C_{in} + 1) \cdot C_{out}$$

The count does not depend on the image size, the stride or the padding. `Conv2d(1,16,3)` has 160, `Conv2d(16,32,3)` 4,640 and `Conv2d(3,32,5)` 2,432. A `Linear(in, out)` has `(in + 1) · out`.

> **Common mistake.** Forgetting the `+1` bias per filter, or that a filter has `C_in` kernels.

## Conv1d, Conv2d, Conv3d

The filter sums over channels and slides over the remaining axes.

| Layer | Input | Slides over | Data | Example |
|---|---|---|---|---|
| `Conv1d` | `[N, C, L]` | L | audio, sensors, time series | `[32,3,100]` → `Conv1d(3,16,3)` → `[32,16,98]` |
| `Conv2d` | `[N, C, H, W]` | H, W | photos, X-rays | `[32,3,224,224]` → `Conv2d(3,32,3,padding=1)` → `[32,32,224,224]` |
| `Conv3d` | `[N, C, D, H, W]` | D, H, W | CT/MRI, video | `[8,1,16,64,64]` → `Conv3d(1,32,3,padding=1)` → `[8,32,16,64,64]` |

## Pooling

Pooling shrinks each feature map with one number per window. It has no weights and keeps the number of channels.

![Max pooling keeps the largest value of each window, average pooling the mean](images/pooling.svg)

| Type | Keeps | Use |
|---|---|---|
| Max (`MaxPool2d`) | largest value | the usual choice |
| Average (`AvgPool2d`) | mean | smoother, peaks get diluted |
| Min (`-MaxPool2d(-x)`) | smallest | dark features on white |
| Global average (`AdaptiveAvgPool2d(1)`) | one number per channel | end of modern CNNs, any input size |

Pooling means less computation, a wider view for later layers and robustness to small shifts. A stride-2 convolution also downsamples, but learns how. In the backward pass, max pooling sends the gradient only to the maximum.

### Receptive field

The receptive field is the number of input pixels one output value can see.

![After two 3x3 convolutions one value depends on 5 input pixels in each direction](images/receptive-field.svg)

Each layer adds `(k − 1) × jump` pixels, and every stride multiplies the jump. Without activations, stacked convolutions still widen the receptive field but equal one linear convolution.

## Flatten and classifier

The first linear layer takes `C × H × W` of the last map. A 64×64 input after two `MaxPool2d(2)` with 32 channels needs `Linear(32*16*16, 10)`.

`torch.flatten(x, 1)`, `nn.Flatten()` and `x.view(x.size(0), -1)` do the same. With global average pooling the linear layer only takes `C`.

### Activations and loss

Put ReLU after each convolution and no activation after the last layer. LeakyReLU, PReLU, GELU or Hardswish can replace ReLU without changing shapes.

| Model returns | Loss |
|---|---|
| raw logits | `nn.CrossEntropyLoss()` |
| `nn.LogSoftmax` output | `nn.NLLLoss()` |

A `LogSoftmax` before `CrossEntropyLoss` is redundant but harmless. A `Softmax` is a real bug: it flattens the gradients.

## Regularisation

| Tool | Code | Note |
|---|---|---|
| L1 | add `λ` × the sum of absolute weights to the loss | pushes some weights to exactly 0 |
| L2 / weight decay | `weight_decay=1e-4` | shrinks big weights; very common |
| Elastic Net | L1 + L2 | sparsity and shrinkage |
| Dropout | `nn.Dropout(0.5)` | classifier heads |
| Spatial dropout | `nn.Dropout2d(0.5)` | drops whole feature maps |
| Batch norm | `nn.BatchNorm2d(C)` | mainly stabilises training; `2C` parameters |
| Early stopping | patience on validation loss | keep the best weights |
| Augmentation | torchvision transforms | more varied images |

Other options: more data, a smaller model, label smoothing, transfer learning, distillation, weight standardisation, gradient centralisation, auxiliary losses, semi- and self-supervised learning and meta-learning.

## Data augmentation

Augment the training split only. Every split gets the same `ToTensor` and `Normalize`.

![The same satellite tile under different augmentations](images/augmentations.png)

| Transform | torchvision | Note |
|---|---|---|
| Flip | `RandomHorizontalFlip`, `RandomVerticalFlip` | never for digits or text |
| Rotation | `RandomRotation(30)` | large angles leave black corners |
| Zoom / crop | `RandomResizedCrop(224)` | |
| Shift / scale | `RandomAffine(0, translate=..., scale=...)` | |
| Colour | `ColorJitter(0.3, 0.3)` | changing light |
| Blur / noise | `GaussianBlur(5)`, `x + 0.1*torch.randn_like(x)` | |
| Erasing | `RandomErasing` (after `ToTensor`) | occlusions |
| Mixup / CutMix | blend or paste two images and their labels | smoother boundaries |

```python
train_tf = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.2, 0.2), T.ToTensor(), T.Normalize(mean, std)])
test_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(mean, std)])
```

ImageNet statistics are mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.

## A full CNN, layer by layer

A LeNet-style network for `1×28×28` images:

| Layer | Output | Parameters |
|---|---|---|
| input | `[N, 1, 28, 28]` | 0 |
| `Conv2d(1, 6, 3)` + ReLU | `[N, 6, 26, 26]` | 60 |
| `MaxPool2d(2)` | `[N, 6, 13, 13]` | 0 |
| `Conv2d(6, 16, 3)` + ReLU | `[N, 16, 11, 11]` | 880 |
| `MaxPool2d(2)` | `[N, 16, 5, 5]` | 0 |
| `Flatten` | `[N, 400]` | 0 |
| `Linear(400, 120)` + ReLU | `[N, 120]` | 48,120 |
| `Linear(120, 84)` + ReLU | `[N, 84]` | 10,164 |
| `Linear(84, 10)` | `[N, 10]` | 850 |
| **Total** | | **60,074** |

N never changes, only convolutions change C, and pooling halves H and W rounding down. The first dense layer holds about 80 % of the weights, which is why modern CNNs use global average pooling.

With batch norm and dropout the usual order is Conv → BatchNorm → ReLU → Pool:

```python
class SmallCNN(nn.Module):                                  # (B, 3, 64, 64)
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu, self.pool = nn.ReLU(), nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(32 * 16 * 16, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))   # (B, 16, 32, 32)
        x = self.pool(self.relu(self.bn2(self.conv2(x))))   # (B, 32, 16, 16)
        return self.fc(self.dropout(torch.flatten(x, 1)))   # logits
```

It has 87,114 parameters. BatchNorm's running statistics are buffers, not parameters.

A residual block keeps channels and size: two `Conv2d(c, c, 3, padding=1)` with BatchNorm and ReLU, then `relu(out + x)`.

## Common errors

| Mistake | Error |
|---|---|
| second conv's `in_channels` ≠ first conv's `out_channels` | `expected input to have 8 channels, but got 16` |
| wrong linear size after flatten | `mat1 and mat2 shapes cannot be multiplied` |
| missing `.unsqueeze(1)` | `expected input to have 1 channels, but got 32` |
| NumPy `float64` input | `Input type (double) and bias type (float) should be the same` |
| float labels | `expected scalar type Long but found Float` |
| missing `super().__init__()` | `cannot assign module before Module.__init__() call` |

Some mistakes raise no error: softmax before cross-entropy, no `model.eval()`, no `zero_grad()`, `argmax(dim=0)` and augmenting the test set.

## Results

A CNN with 482,058 parameters trained on EuroSAT satellite tiles with [eurosat_cnn.py](eurosat_cnn.py) reaches 80.1% test accuracy (1,000 tiles per class, 15 epochs).

![Test tiles with predicted and true land use](images/eurosat-predictions.png)

![Confusion matrix on the test set](images/eurosat-confusion.png)

---

Previous: [3. Training](../03-training/README.md) · Next: [5. Transfer learning](../05-transfer-learning/README.md)
