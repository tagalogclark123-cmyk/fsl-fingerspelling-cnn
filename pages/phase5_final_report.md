# Phase 5: Final report

**Reading Hands: Recognizing Filipino Sign Language Fingerspelling with a Convolutional Neural Network**

*Group 2, Deep Learning Final Project, December 2026*

*Clark James Tagalog, Arcel Joy Bacuetes, Althea Jade Panilag, Edrian Jugan, Zynea Elizabeth Balistoy*

## Abstract

We trained a convolutional neural network to recognize the 24 static letters of the manual alphabet used in Filipino Sign Language fingerspelling, using the public Sign Language MNIST dataset (34,627 grayscale images of 28×28 pixels) as a stand-in for FSL data. Before modeling, we found that 95.9% of the validation images we could carve from the training data have near-copies in the training set, while only 12.0% of the official test images do, so validation accuracy saturates at 100% and cannot rank models. We therefore fixed the final configuration in advance and used the held-out test set only for analysis and one final evaluation. A VGG-style CNN with 875,128 parameters, batch normalization, dropout and data augmentation reached 99.99% test accuracy (1 error in 7,172 images) after 25 minutes of CPU training, against 82.3% for a nearest-neighbor baseline and 93.8% for the same network without regularization. An ablation study shows each regularizer adding test accuracy. Robustness tests and saliency maps temper the result: accuracy drops to 37% under moderate Gaussian noise and to 23% at 45° rotation, and the network partly attends to background regions. A post-hoc retraining with noise augmentation restored accuracy under that noise to 99.5% without hurting clean accuracy, but did not help with rotation. The model works on this benchmark; a usable FSL tool would need data from Filipino signers, wider augmentation and a hand-detection step.

## 1. Title and background

### The problem

Republic Act No. 11106 (2018) made Filipino Sign Language the national sign language of the Filipino Deaf and the official sign language of government in transactions involving Deaf people. It requires FSL interpreters in courts and other tribunals for proceedings involving a Deaf person, and it involves broadcasters in providing FSL interpretation {cite}`ra11106`. Qualified interpreters are few, and most hearing Filipinos do not sign, so the law's promise of access depends on human resources the country does not yet have.

Fingerspelling is the part of signing used for names, places and words that have no sign of their own. FSL's one-handed manual alphabet derives from the American manual alphabet {cite}`wiki_fsl`. Recognizing a single static letter from an image is a narrow, well-defined problem, and a useful first component for learning tools and assistive applications.

### Why deep learning

Static hand shapes vary with the signer, angle, distance and lighting, and several letters differ only by the position of the thumb. Hand-crafted features break under this variation. A CNN learns features directly from labeled images, from edges in early layers to finger shapes in later ones, which makes it the standard tool for image classification {cite}`lecun1998`.

## 2. Objectives

| # | Objective | Outcome |
|---|---|---|
| 1 | Reach at least 95% accuracy on a test set never used for decisions | 99.99% |
| 2 | Measure the contribution of batch normalization, dropout and augmentation | Ablation study, Section 4.2 |
| 3 | Study the effect of the learning rate | Three-value study, Section 4.3 |
| 4 | Report per-letter metrics and analyze which letters are confused | Sections 4.4–4.5 |
| 5 | Test robustness to camera-like conditions and state the limits honestly | Section 4.6 |

## 3. Methodology

### 3.1 Dataset

Sign Language MNIST {cite}`signmnist_kaggle` (CC0), via a Hugging Face mirror {cite}`signmnist_hf`: 27,455 training and 7,172 test images, 28×28 grayscale, 24 classes (A–Y without J; J and Z require motion). Classes are roughly balanced (813 to 1,100 training images per letter).

### 3.2 Preprocessing

Rows reshaped to 1×28×28 tensors; pixels scaled to [0, 1]; labels remapped to 0–23; a stratified 15% of the training rows held out as validation (seed 42), giving 23,335 / 4,120 / 7,172 images for training / validation / test. Training images are augmented on the fly with random rotation (±12°), translation (±10%) and scaling (0.9–1.1). No horizontal flips, since a mirrored hand shape is a different sign.

### 3.3 Near-duplicate analysis

For 2,000 validation and 2,000 test images we computed the RMS pixel distance to the closest training image.

| | Validation | Test |
|---|---|---|
| Near-copy in training (RMS < 0.05) | 95.9% | 12.0% |
| 1-nearest-neighbor accuracy | 99.8% | 82.3% |

This shaped the whole method: validation accuracy cannot separate models, so the final configuration was fixed in advance; validation loss (which has no ceiling) drives checkpointing, the learning-rate schedule and early stopping; and test results are reported for every experiment as analysis but never used to choose.

### 3.4 Model

A VGG-style CNN {cite}`simonyan2015vgg`: two blocks of [3×3 convolution → batch norm {cite}`ioffe2015bn` → ReLU] ×2 → 2×2 max pooling → dropout 0.25, with 32 and 64 filters, followed by a 256-unit dense layer with batch norm, ReLU and dropout 0.5 {cite}`srivastava2014dropout`, and a 24-way output. 875,128 parameters, 92% of them in the first dense layer.

### 3.5 Training and evaluation

| Setting | Value |
|---|---|
| Loss / optimizer | Cross-entropy / Adam {cite}`kingma2015adam`, lr 1e-3, weight decay 1e-4 |
| Batch size | 128 |
| Schedule | Halve lr when validation loss stalls for 2 epochs |
| Stopping | Up to 30 epochs; early stopping patience 6; keep lowest-validation-loss weights |
| Hardware | Laptop CPU (8 threads), PyTorch {cite}`paszke2019pytorch` |
| Metrics | Accuracy, top-3 accuracy, macro/weighted precision, recall, F1, confusion matrix {cite}`pedregosa2011sklearn` |
| Extra analyses | Ablation, learning-rate study, robustness to rotation/noise/brightness, feature maps, SmoothGrad saliency |

## 4. Results and discussion

### 4.1 Final model

```{figure} figures/training_curves.png
:width: 100%

Training curves of the final model.
```

| Model | Test accuracy | Test errors | Macro F1 |
|---|---|---|---|
| Nearest-neighbor lookup (no learning) | 82.3%* | n/a | n/a |
| Plain CNN (8 epochs) | 93.8% | 445 | 0.929 |
| Final CNN (30 epochs) | **99.99%** | 1 | 0.9998 |

\*Estimated on a random sample of 2,000 test images.

The final model ran all 30 epochs; the lowest validation loss came at epoch 28. Its one test error is a T predicted as X with 52% confidence.

### 4.2 Ablation study

```{figure} figures/ablation.png
:width: 85%

Validation and test accuracy as each technique is added (8 epochs each).
```

| Configuration | Val. accuracy | Test accuracy | Gap |
|---|---|---|---|
| Plain CNN | 100% | 93.80% | 6.20 |
| + Batch norm | 100% | 95.58% | 4.42 |
| + Dropout | 100% | 98.03% | 1.97 |
| + Augmentation | 100% | 99.53% | 0.47 |

Every configuration reaches 100% on validation; only the test set separates them. Each regularizer closes part of the gap between validation and test accuracy. The validation loss would have ranked the dropout-only model above the augmented one (0.00010 vs 0.00176) even though the augmented model makes a quarter as many test errors (34 vs 141). Fixing the configuration in advance, on the domain argument that real hands vary in pose, avoided that trap.

### 4.3 Learning rate

| Learning rate | Best val. loss | Test accuracy |
|---|---|---|
| 1e-2 | 0.0038 | 99.96% |
| 1e-3 | 0.0018 | 99.53% |
| 1e-4 | 0.1281 | 95.62% |

1e-4 learns too slowly for an 8-epoch budget, and 1e-2 is unstable early (validation accuracy fell to 82% at epoch 3). Validation loss prefers 1e-3, and we kept it. On the test set, though, 1e-2 made only 3 errors to 1e-3's 34, consistent with the idea that noisier optimization can generalize better. With one seed per setting, we treat this as a lead to test with repeated runs, not a finding.

### 4.4 Per-letter results and confusions

The final model's per-letter precision and recall are all 1.0 except T (recall 0.996) and X (precision 0.996), the two sides of its single error. To find out which letters are hard, we analyzed the 445 errors of the plain CNN.

```{figure} figures/confusion_plain.png
:width: 80%

Confusion matrix of the plain CNN on the test set.
```

Its errors cluster in families of similar hand shapes: closed fists that differ only in thumb position (M→S 40 errors, M→N 21, N→T 21), two raised fingers that are together, spread or crossed (U→R 24, V→R 20; R had the lowest F1, 0.67), and sideways hands (H→G 24). The most frequent single confusion, T→X (45 errors, 18% of all test T's), comes from test photos where the T is held sideways. Several of the worst letters are photographed at a different angle in the test session, which is why rotation augmentation helped them most: R rose from an F1 of 0.67 to 1.00 and T from 0.73 to 0.998.

### 4.5 What the network attends to

```{figure} figures/saliency.png
:width: 100%

SmoothGrad saliency maps {cite}`smilkov2017smoothgrad`, a refinement of gradient saliency {cite}`simonyan2014saliency`.
```

First-layer feature maps behave as edge detectors at different orientations, and second-block maps respond to larger parts such as fingertips. SmoothGrad saliency maps focus on the fingers and thumb for letters like B and E, but for L, V and Y much of the attention falls on background next to the fingers. Some of this is the hand's silhouette, which is useful; some may be background specific to this dataset's photo sessions, which would not carry over to new settings.

### 4.6 Robustness

```{figure} figures/robustness.png
:width: 100%

Final model accuracy on perturbed test images.
```

Brightness shifts of ±0.3 cost at most 4 points. Rotation is handled up to 20° (98.8%) but accuracy falls to 82.2% at 30° and 23.1% at 45°. Gaussian noise is the clearest weakness: 87.2% at σ = 0.05 and 37.3% at σ = 0.10. The dataset's images are clean, so the model never learned to ignore sensor noise.

```{figure} figures/robustness_compare.png
:width: 100%

Final model (blue) and the same configuration retrained with noise augmentation (green). The second model is a post-hoc experiment.
```

As a post-hoc follow-up, designed after seeing these results and so reported separately from the final model, we retrained the same configuration for 30 epochs with Gaussian noise (σ up to 0.1) added to training images. Accuracy at σ = 0.10 rose from 37.3% to 99.5%, clean test accuracy stayed at 100% (0 errors), and rotation robustness did not change. Each augmentation buys robustness only to the variation it simulates.

### 4.7 Challenges

1. **Data leakage risk from near-duplicates.** Found by looking at class-average images, measured directly, and handled through the evaluation rules above.
2. **Choosing between models with an uninformative validation set.** Resolved by fixing the design in advance and reporting conflicts openly.
3. **Compute.** CPU-only training slowed severalfold on battery power. We shortened the experiments to 8 epochs, logged time per epoch, and enabled flush-to-zero for denormal floats as a precaution.
4. **Data for the actual target language.** The best-documented FSL alphabet dataset requires an approved request {cite}`inthewild_fsl`, and the FSL collections that can be downloaded right away (on Roboflow Universe) do not document their size, labeling or quality.

### 4.8 Possible improvements

1. **Data from Filipino signers.** The In-The-Wild FSL Alphabet Dataset (8,100 images, 100 participants) {cite}`inthewild_fsl` would replace the American stand-in. With that many participants, validation could be split by signer, which would remove the near-duplicate problem at its source.
2. **Wider augmentation.** Noise augmentation already worked (Section 4.6). Larger rotations, blur and background replacement would target the weaknesses that remain.
3. **Several seeds per experiment.** Every comparison here uses a single run. The learning-rate result in particular needs repeats before we rely on it.
4. **Hand detection before classification.** Locating and cropping the hand first would leave the classifier less background to attend to (Section 4.5).
5. **Motion letters and Filipino letters.** J, Z, Ñ and NG need movement or are missing from the data. They would call for video or hand landmarks and a sequence model such as an LSTM or a small transformer.

## 5. Conclusion and reflection

### Key findings

1. A compact CNN trained from scratch on a laptop CPU recognizes the 24 static fingerspelling letters of this dataset almost perfectly: 99.99% test accuracy, macro F1 0.9998.
2. Regularization, not model size, made the difference. Batch normalization, dropout and augmentation each improved test accuracy, cutting the plain CNN's 445 errors to 34 at equal training time.
3. The dataset's validation images are near-copies of its training images. Validation accuracy and even validation loss could not identify the better model; only a separately photographed test set could.
4. The benchmark score overstates real-world readiness. The model fails under moderate noise and large rotations, and saliency maps suggest it partly relies on background. Targeted augmentation fixes a specific weakness (noise: 37% → 99.5%) but only that one.

### Lessons learned

- **Look at the data before modeling.** One figure of class-average images led to the most important finding of the project. Without it, we would have reported 100% validation accuracy and believed it.
- **Decide how you will choose before you see results.** Because we fixed the configuration and the role of the test set in advance, we could report results that contradicted our validation metric without having to explain away a choice made after the fact.
- **A high score answers a narrow question.** 99.99% means the model separates these 24 classes in this dataset's photos. It does not mean the model reads FSL. Stating that difference is part of the result.
- **Engineering issues are real issues.** Battery throttling, a capitalization bug in a CSV column, and a class-index mix-up in a plotting function all cost time. Small smoke tests caught most of them early.

### Real-world impact

The direct use of this model is educational: a fingerspelling practice tool that checks a learner's hand shape against a webcam image, under controlled lighting and with the hand centered. That alone could support FSL learning among hearing family members, teachers and service workers, whom RA 11106 implicitly asks to meet Deaf Filipinos halfway. The road from there to an interpreting aid is long: FSL data from Filipino signers, a hand detector, robustness to real cameras, the motion letters (J, Z, Ñ, NG), and, beyond fingerspelling, the grammar, movement and facial expression of FSL itself. Any such tool should be built with the Deaf community, and should support human interpreters rather than replace them.

## 6. References and code repository

- **Code, results and this book:** <https://github.com/tagalogclark123-cmyk/fsl-fingerspelling-cnn>
- **Published site:** <https://tagalogclark123-cmyk.github.io/fsl-fingerspelling-cnn>
- **Dataset:** Sign Language MNIST (CC0) {cite}`signmnist_kaggle`, mirror {cite}`signmnist_hf`
- **Frameworks:** PyTorch {cite}`paszke2019pytorch`, scikit-learn {cite}`pedregosa2011sklearn`, matplotlib {cite}`hunter2007matplotlib`, Jupyter Book {cite}`jupyterbook`

The full bibliography is on the [References](references.md) page, and the steps to regenerate every number and figure are on the [Reproducibility](reproducibility.md) page.
