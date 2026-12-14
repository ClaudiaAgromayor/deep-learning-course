# 5. Transfer learning

Don't start from zero. A network trained on ImageNet's 1.2 million images already knows edges, textures and shapes, so you keep it and replace only its last layer.

**Code:** [transfer_learning.py](transfer_learning.py)

## Backbone and head

![The pretrained backbone is reused and only the head is replaced](images/source-target.svg)

| Term | Meaning |
|---|---|
| Pretrained model | a network already trained on a large related task |
| Source task | where the knowledge comes from (ImageNet, 1000 classes) |
| Target task | your problem, usually with little data |
| Backbone | layers that turn an image into features (`conv1` … `avgpool` in ResNet-18, giving `(B, 512)`) |
| Head | last layer, mapping features to classes (`fc = Linear(512, 1000)`) |

Transfer learning reuses weights, not the source data. `weights=None` gives the same architecture with random weights, which is training from scratch.

### Why the backbone can be reused

| Depth | Learns | What to do |
|---|---|---|
| Early | edges, colours, corners, textures | keep frozen |
| Middle | shapes and object parts | fairly general |
| Deep | whole objects of the original task | unfreeze first |
| Head | how to combine features for the classes | replace |

The first filters of a pretrained ResNet-18 are edge, line and colour detectors:

![First-layer filters of a pretrained ResNet-18](images/resnet-filters.png)

### When it pays off

It helps most with little data, roughly 1,000 to 10,000 images, as in medical or industrial problems. Fewer weights are trained, so it is faster, cheaper, overfits less and usually generalises better. The gap to training from scratch shrinks as data grows.

## Three strategies

![Which blocks of the network are trained in each strategy](images/strategies.svg)

| | Feature extraction | Partial fine-tuning | Full fine-tuning |
|---|---|---|---|
| Trained | new head | deep blocks + head | everything |
| ResNet-18, 6 classes | 3,078 | 8,396,806 | 11,179,590 |
| Learning rate | 1e-3 | 1e-4 | 1e-4 or lower |
| Cost | low | medium | high |
| Overfitting risk | lower | moderate | higher |
| Use when | small dataset, similar to ImageNet | feature extraction isn't enough | large or very different dataset |

![How much to train depends on how much data there is and how similar it is](images/choose-strategy.svg)

All three are transfer learning. More trainable weights is not automatically better with little data.

## Feature extraction

```python
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for param in model.parameters():
    param.requires_grad = False
model.fc = nn.Linear(model.fc.in_features, num_classes)   # new layers are trainable
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)
```

The new head has `512 × C + C` parameters. Frozen tensors keep `.grad = None`.

> **Common mistake.** Freezing after replacing `fc` also freezes the head, and `loss.backward()` fails with `element 0 of tensors does not require grad`.

## Freezing is not `eval()`

`requires_grad` decides what learns; `train()` / `eval()` decides how layers behave.

BatchNorm has parameters (γ, β), which freezing stops, and buffers (running mean and variance), which it doesn't. In `train()` mode the buffers keep changing even with every parameter frozen.

| Mechanism | Controls | Does not |
|---|---|---|
| `requires_grad = False` | whether a weight updates | change BatchNorm or Dropout |
| `train()` / `eval()` | Dropout and BatchNorm behaviour | freeze anything or stop gradients |
| `torch.no_grad()` | whether the graph is built | switch mode |

| During training | Feature extraction | Partial | Full |
|---|---|---|---|
| Set modes with | `model.eval(); model.fc.train()` | `model.eval(); model.layer4.train(); model.fc.train()` | `model.train()` |
| Validation and test | `eval()` | `eval()` | `eval()` |

## Fine-tuning

```python
for param in model.layer4.parameters():
    param.requires_grad = True
optimizer = torch.optim.Adam([{"params": model.layer4.parameters(), "lr": 1e-4},
                              {"params": model.fc.parameters(), "lr": 1e-3}])
```

Pretrained weights are already good, so big steps would overwrite them (catastrophic forgetting). The random head can take a larger rate.

A safe order is to train the head first, then unfreeze the deep block with a small rate. This stops the random head from sending large, noisy gradients into the backbone.

For full fine-tuning there's no freezing loop: replace the head and pass `model.parameters()` with a small rate.

## Preprocessing

The input must look like what the backbone was trained on: 3 channels and ImageNet statistics.

```python
tf = T.Compose([T.Resize((96, 96)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
```

`Normalize` needs a tensor, so `ToTensor` goes first. For grey images use `T.Grayscale(num_output_channels=3)`. The official size is resize 256 and crop 224, but adaptive average pooling accepts other sizes.

To show a normalised tensor again: `(image * std + mean).permute(1, 2, 0).clamp(0, 1)`.

| Weights | Meaning |
|---|---|
| `ResNet18_Weights.DEFAULT` | best available (V1 for ResNet-18) |
| `ResNet18_Weights.IMAGENET1K_V1` | fixed version, reproducible (69.76 % top-1) |
| `weights.transforms()` | the preprocessing those weights expect |
| `weights=None` | random initialisation |
| `pretrained=True` | old API, deprecated |

## Other backbones

Only the name of the head changes.

| Model | Year | Key idea | Head |
|---|---|---|---|
| AlexNet | 2012 | deep CNN, ReLU, dropout, GPU | `classifier[6]` |
| VGG-16 | 2014 | stacked 3×3 filters, 138M weights | `classifier[6]` |
| Inception | 2014 | parallel filter sizes | `fc` |
| ResNet-18/50 | 2015 | skip connections; reliable baseline | `fc` |
| DenseNet | 2017 | each layer sees all earlier maps | `classifier` |
| MobileNetV3 | | light, for phones | `classifier[3]` |
| EfficientNet | | scales depth, width and size together | `classifier[1]` |
| ConvNeXt | | CNN with Transformer ideas | `classifier[2]` |
| ViT / Swin | | attention over patches | `heads.head` / `head` |

| Area | Pretrained models |
|---|---|
| Image features | DINOv2, DINOv3 |
| Image–text | CLIP, SigLIP |
| Detection / segmentation | YOLO, Faster R-CNN, DETR / U-Net, DeepLabV3, SAM 2 |
| Language | BERT, RoBERTa, DeBERTa, Llama, Qwen, Mistral |
| Audio / video | Wav2Vec 2.0, Whisper, AST / VideoMAE, Video Swin |

A residual block keeps the shape so that `x + F(x)` works. When channels or size change, ResNet puts a 1×1 convolution on the skip path.

## Multitask learning

One shared backbone feeds several heads, trained on a weighted sum of losses $\lambda_1L_1+\lambda_2L_2+\lambda_3L_3$. The weights balance losses with different scales.

![One backbone feeding three heads, with a weighted sum of losses](images/multitask.svg)

## Federated learning

When data can't leave its owner, the model travels instead. Clients train locally and send only weights or gradients to a server, which aggregates them.

![Federated learning: the data stays with each client and only weights travel](images/federated.svg)

Transfer learning shares a pretrained model, multitask learning shares layers between tasks, and federated learning shares updates.

## Results

[transfer_learning.py](transfer_learning.py) with MobileNetV3-Small on 1,000 EuroSAT tiles, 3 epochs:

| Strategy | Trainable weights | Validation | Test |
|---|---|---|---|
| from scratch | 1,528,106 | 50.0% | 54.8% |
| feature extraction | 10,250 | 84.3% | 83.7% |
| partial fine-tuning | 66,698 | 82.0% | 81.5% |
| full fine-tuning | 1,528,106 | 79.7% | 74.8% |

With this little data and so few epochs, training only the head works best. In all three transfer runs the new head uses 1e-3 and the unfrozen pretrained weights 1e-4.

---

Previous: [4. Convolutional networks](../04-cnn/README.md) · Next: [6. Optimization](../06-optimization/README.md)
