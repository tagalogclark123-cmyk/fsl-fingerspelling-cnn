# Phase 3: Model design and initial experiments

This phase covers the network we designed, how we train it, and the first experiments we ran to check that each part works.

## 1. Choosing the algorithm

The input is a small grayscale image and the output is one of 24 labels, so this is image classification, the problem convolutional neural networks were built for {cite}`lecun1998`. A CNN fits for three reasons:

- **Local patterns.** A finger, a knuckle or a gap between fingers is a local pattern of pixels. Convolution filters look at small neighborhoods and are well suited to detect them.
- **Position tolerance.** The same filter slides over the whole image, so a finger is detected wherever it appears. Max pooling adds some tolerance to small shifts.
- **Fewer parameters.** Weight sharing means a convolution layer needs far fewer weights than a fully connected layer on the same image, which reduces overfitting.

We did not use a pretrained network such as ResNet. Those expect 224×224 color images, and upscaling 28×28 grayscale images by a factor of eight adds no information. A small network trained from scratch suits this data, trains on a CPU in minutes, and lets us explain every layer.

## 2. Architecture

The design follows the VGG pattern {cite}`simonyan2015vgg`: pairs of 3×3 convolutions followed by max pooling, with the number of filters doubling after each pooling step.

```text
Input 1×28×28
│
├─ Block 1:  Conv 3×3 (32) → BN → ReLU → Conv 3×3 (32) → BN → ReLU → MaxPool 2×2 → Dropout 0.25
│            output 32×14×14
├─ Block 2:  Conv 3×3 (64) → BN → ReLU → Conv 3×3 (64) → BN → ReLU → MaxPool 2×2 → Dropout 0.25
│            output 64×7×7
└─ Classifier: Flatten (3136) → Linear 256 → BN → ReLU → Dropout 0.5 → Linear 24
               output: 24 class scores (logits)
```

| Layer | Output shape | Parameters |
|---|---|---|
| Conv 1→32, 3×3 | 32×28×28 | 320 |
| BatchNorm | 32×28×28 | 64 |
| Conv 32→32, 3×3 | 32×28×28 | 9,248 |
| BatchNorm | 32×28×28 | 64 |
| MaxPool 2×2, Dropout | 32×14×14 | 0 |
| Conv 32→64, 3×3 | 64×14×14 | 18,496 |
| BatchNorm | 64×14×14 | 128 |
| Conv 64→64, 3×3 | 64×14×14 | 36,928 |
| BatchNorm | 64×14×14 | 128 |
| MaxPool 2×2, Dropout | 64×7×7 | 0 |
| Linear 3136→256 | 256 | 803,072 |
| BatchNorm | 256 | 512 |
| Linear 256→24 | 24 | 6,168 |
| **Total** | | **875,128** |

The convolution blocks hold only 65,376 parameters. The first fully connected layer holds 803,072, or 92% of the model. This is typical of small CNNs and is the reason the heaviest dropout (0.5) sits in the classifier.

### Design choices

| Choice | Reason |
|---|---|
| 3×3 kernels, padding 1 | Two stacked 3×3 convolutions see a 5×5 area with fewer weights than one 5×5 filter, and add an extra non-linearity. Padding keeps the image size until pooling. |
| Two blocks, not three | After two poolings the map is 7×7. A third pooling would shrink it to 3×3, losing the spatial layout of the fingers. |
| ReLU | Cheap to compute and avoids the vanishing gradients of sigmoid and tanh, as covered in class. |
| Batch normalization | Normalizes each layer's inputs per mini-batch, which allows larger learning rates and faster, steadier training {cite}`ioffe2015bn`. |
| Dropout | Randomly zeroes activations during training so the network cannot rely on any single feature {cite}`srivastava2014dropout`. We use 0.25 after the convolution blocks and 0.5 in the dense layer. |
| No softmax layer | `nn.CrossEntropyLoss` applies log-softmax itself. Softmax is applied only when we need probabilities. |

## 3. Training procedure

The training loop is in `src/train.py`. It is plain PyTorch, so every step is visible.

| Setting | Value | Why |
|---|---|---|
| Loss | Cross-entropy | Standard for single-label multi-class classification |
| Optimizer | Adam {cite}`kingma2015adam`, learning rate 1e-3 | Adapts the step size per parameter; 1e-3 is the usual starting point |
| Weight decay | 1e-4 | Mild L2 penalty on weights |
| Batch size | 128 | Fits easily in memory and gives stable gradient estimates |
| LR schedule | `ReduceLROnPlateau`: halve the learning rate if validation loss has not improved for 2 epochs | Larger steps early, finer steps once progress slows |
| Early stopping | Stop if validation loss has not improved for 6 epochs; keep the weights from the epoch with the lowest validation loss | Avoids training past the point of benefit |
| Max epochs | 30 for the final model, 8 for each experiment | |
| Augmentation | Random rotation ±12°, shift ±10%, scale 0.9–1.1, training images only | Simulates variation in hand position |
| Seed | 42 | Repeatable runs |

Each epoch runs one pass over the training data, then measures loss and accuracy on the validation set. Validation results drive the learning-rate schedule, early stopping, and the choice of the best weights. The test set is not touched during training.

### Why validation loss and not validation accuracy

Our first version of the training loop used validation accuracy for all three decisions, which is the usual choice. In our first runs, validation accuracy reached exactly 100% by the third epoch and stayed there. From that point the loop could not tell a better epoch from a worse one: "best epoch" just meant "first epoch to reach 100%", and the learning-rate schedule and early stopping reacted only to that flat line.

Validation loss does not have this ceiling. Even when every validation image is classified correctly, the loss keeps falling as the model becomes more confident on the right answers, and rises if it becomes overconfident on wrong ones. We switched all three decisions to validation loss. This is another consequence of the near-duplicate problem from Phase 2.

## 4. Initial experiments

### Smoke test

Before running long experiments we checked that the pipeline works end to end: a random input of shape 4×1×28×28 gives an output of shape 4×24, and the model has the expected 875,128 parameters. Then we trained the full configuration for a single epoch:

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy | Time |
|---|---|---|---|---|---|
| 1 | 1.378 | 60.3% | 0.257 | 95.8% | 48 s |

Validation accuracy is far above training accuracy after one epoch. This looks backwards, but it has two causes. Training accuracy is measured on augmented images with dropout active, which is harder than the clean validation images. And, as Phase 2 showed, 96% of validation images have near-copies in the training set.

Training took about 48 seconds per epoch on a laptop CPU (8 threads), fast enough to plan a full ablation study.

### Two practical problems

Running the experiments on a laptop raised two problems that had nothing to do with the model, and both cost us time.

1. **A sudden slowdown.** In the first attempt at the ablation study, the plain CNN slowed from about 45 seconds per epoch to about 4 minutes at epoch 8, when its training loss had fallen to around 0.0001. One known cause of this pattern is "denormal" floating-point values: numbers so close to zero that CPUs process them very slowly. We added `torch.set_flush_denormal(True)`, which rounds such values to zero, as a precaution. Values that small (below 10⁻³⁸) do not change results in any meaningful way. We cannot say for certain that denormals were the cause, because other work was running on the laptop at the same time.
2. **Battery power.** The laptop throttles its CPU when unplugged. Our epochs took roughly twice as long on battery. Long runs should be done plugged in.

### First experiment: a plain CNN

Our first real experiment trained the network with batch normalization, dropout and augmentation all switched off, for 8 epochs. This is the starting point of the ablation study in Phase 4.

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Train accuracy | 59.3% | 97.6% | 99.7% | 99.5% | 99.6% | 99.7% | 100% | 100% |
| Validation accuracy | 90.4% | 99.1% | 100% | 98.8% | 99.98% | 100% | 100% | 100% |
| Validation loss | 0.275 | 0.033 | 0.002 | 0.033 | 0.004 | 0.0006 | 0.0002 | 0.0002 |

The plain network fits the training data perfectly within seven epochs, and validation accuracy matches it. The spike in validation loss at epoch 4 (0.002 to 0.033) shows that training without batch normalization is a little unstable, though it recovers.

On the held-out test set, scored only to measure the generalization gap and not to make any decision, the plain CNN reached **93.8%**. That is far above the 82.3% of the nearest-neighbor baseline from Phase 2, so the network has learned more than pixel matching. But it is 6.2 points below its own validation accuracy, which is the near-duplicate effect from Phase 2 showing up in a trained model. A model that scores 100% on validation and 93.8% on new photos is overfitting to the particular photos it was trained on.

## 5. Progress and challenges this phase

**Done.** Architecture designed and tested; training loop with LR scheduling, early stopping and checkpointing; experiment framework that runs each configuration with the same seed and records validation and test results; first baseline run.

**Challenges.**
- Validation accuracy saturating at 100%, which forced the switch to validation loss for all training decisions.
- The laptop slowdowns described above.
- Deciding how to use test results in the experiments without leaking them into decisions. We settled on a rule: every run is scored on the test set for analysis, but the final configuration was fixed in advance (batch normalization, dropout, augmentation, learning rate 1e-3), and the experiments only measure what each part contributes.

**Next phase.** Complete the ablation and learning-rate studies, train the final model for longer, and evaluate it in detail.
