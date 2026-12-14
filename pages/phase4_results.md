# Phase 4: Results, tuning and discussion

This phase reports the ablation study, the learning-rate study, the final model's test results, an error analysis, robustness tests, and a look at what the network has learned.

## 1. Ground rules for this phase

Phase 2 showed that validation accuracy on this dataset is close to meaningless (96% of validation images have near-copies in training), and Phase 3 showed that it saturates at 100% within a few epochs. To avoid fooling ourselves, we fixed three rules before running the experiments:

1. The final configuration was decided in advance: batch normalization, dropout, data augmentation, Adam with learning rate 1e-3. It is the default in `src/train.py`.
2. Every experiment uses the same seed (42) and the same number of epochs (8), and is scored on both the validation and the test set.
3. Test scores are used to analyze what each technique contributes. They are not used to choose or change the final model.

Rule 3 turned out to matter twice in this phase, as the sections below show.

## 2. Ablation study

Starting from a plain CNN, we switched on one technique at a time.

```{figure} figures/ablation.png
:name: fig-ablation
:width: 90%

Best validation accuracy (blue) and test accuracy (orange) for each step of the ablation. 8 epochs each, same seed.
```

| Configuration | Best val. accuracy | Best val. loss | Test accuracy | Val. − test gap | Time |
|---|---|---|---|---|---|
| A. Plain CNN | 100% | 0.00017 | 93.80% | 6.20 pts | 7.0 min |
| B. + Batch normalization | 100% | 0.00053 | 95.58% | 4.42 pts | 3.6 min |
| C. + Dropout | 100% | 0.00010 | 98.03% | 1.97 pts | 6.7 min |
| D. + Data augmentation | 100% | 0.00176 | **99.53%** | 0.47 pts | 10.3 min |

(Run times vary with laptop load: run A started while the laptop was throttled.)

Every row scores 100% on validation, so validation accuracy says nothing about which configuration is better. The test column tells the real story: each technique adds accuracy on new images, and the gap to validation accuracy closes from 6.2 points to under half a point.

**Batch normalization (+1.8 points).** Batch norm mostly made training smoother. Without it, validation loss jumped at epoch 4; with it, training and validation loss fell steadily every epoch, and the model reached 100% training accuracy after only two epochs. It also helped generalization, but it did nothing to stop the model memorizing the training set.

**Dropout (+2.5 points).** Dropout made the biggest difference among the regularizers that did not change the data. With half the dense-layer units dropped at random, the network cannot rely on a few pixel patterns that happen to identify specific training photos. It has to spread the evidence over many features, and those features carry over to new photos better.

**Data augmentation (+1.5 points, 76% fewer test errors).** Augmentation took test accuracy from 98.03% to 99.53%, which cuts the number of test errors from 141 to 34. Rotated, shifted and rescaled copies of each training image mean the network never sees exactly the same picture twice, which makes memorizing near-copies impossible. The training curves show this directly.

```{figure} figures/regularization_effect.png
:name: fig-reg
:width: 95%

Training and validation loss (log scale) for the plain CNN and the full model. Without regularization, training loss falls to about 0.0001 and the model has memorized the training set. With augmentation, training loss stays far higher than validation loss, because the training images are harder than the validation images.
```

### The validation set would have chosen the wrong model

Look at the validation loss column. If we had used it to choose between configurations, we would have picked C (dropout without augmentation, loss 0.00010) over D (with augmentation, loss 0.00176). Test accuracy says the opposite: D makes 34 errors and C makes 141.

The reason is the near-duplicates. Configuration C is extremely confident on validation images because it has nearly seen them before, so its validation loss is tiny. Augmentation trains the model on varied versions of each image, which makes it a little less confident on exact near-copies and much better on new photos. A validation set full of near-copies rewards the first behavior and cannot see the second.

This is why we fixed the configuration in advance on the basis of what we knew about the problem (real hands vary in angle, position and distance, and augmentation simulates that). The ablation confirms that the decision was right, but it was not how we made it. Had we let this validation set choose, we would have shipped a worse model. A validation set whose images come from different signers or sessions than the training set, which this dataset does not allow, would avoid the problem.

## 3. Learning-rate study

Our course notebook on hyperparameters advises tuning the learning rate first, on a log scale. We trained the full configuration with three values, ten times apart.

```{figure} figures/lr_study.png
:name: fig-lr
:width: 95%

Training loss (left, log scale) and validation accuracy (right) for three learning rates.
```

| Learning rate | Best val. accuracy | Best val. loss | Final train accuracy | Test accuracy |
|---|---|---|---|---|
| 1e-2 | 99.98% | 0.0038 | 96.2% | 99.96% |
| 1e-3 (chosen in advance) | 100% | 0.0018 | 98.3% | 99.53% |
| 1e-4 | 99.0% | 0.1281 | 88.3% | 95.62% |

**1e-4 is too small.** After 8 epochs the model is still learning: training accuracy is 88.3% and validation loss is 0.128, about 70 times higher than at 1e-3. It would probably catch up with many more epochs, but it wastes compute.

**1e-2 is unstable early on.** At epoch 3, validation accuracy dropped from 95.5% to 82.4% and validation loss jumped to 0.57 before recovering. With Adam, a learning rate of 1e-2 is large, and some updates overshoot.

**1e-2 scored best on the test set.** It made only 3 errors on 7,172 test images, against 34 at 1e-3. By our rules this does not change the final model: on validation loss, 1e-3 is better (0.0018 against 0.0038). But it is worth explaining. Large learning rates add noise to training, and that noise can act as a regularizer that steers the network toward solutions that generalize better. That would fit the pattern we see: the noisier run generalized better, just as the augmented run did. We also have to be careful. This is one run per learning rate with one seed, and the difference between 3 and 34 errors could partly be luck. Checking it properly would need several seeds per setting, which is the first experiment we would run with more time.

## 4. Training the final model

The final model uses the configuration fixed in advance (batch normalization, dropout, augmentation, learning rate 1e-3) and was trained for up to 30 epochs.

```{figure} figures/training_curves.png
:name: fig-curves
:width: 100%

Final model: loss, accuracy and learning rate per epoch.
```

| | Value |
|---|---|
| Epochs run | 30 (early stopping never triggered) |
| Best epoch (lowest validation loss) | 28 |
| Best validation loss | 0.0000125 |
| Validation accuracy at best epoch | 100% |
| Training accuracy, last epoch | 99.8% (on augmented images, with dropout on) |
| Learning-rate reductions | 1e-3 → 5e-4 after epoch 17, → 2.5e-4 after epoch 27 |
| Training time | 25 minutes on a laptop CPU |

Training accuracy stays below validation accuracy for the whole run, because training images are augmented and dropout is active during training. Validation loss kept falling slowly. Each time it stalled, the scheduler halved the learning rate, and the smaller steps helped: after the first cut, validation loss fell from 0.0030 at epoch 17 to 0.0001 at epoch 18. The curves show no sign of overfitting: training loss and validation loss fall together.

## 5. Test set evaluation

The test set (7,172 images, never used for any decision) was evaluated once, after training.

| Metric | Final model |
|---|---|
| Accuracy | **99.99%** (7,171 / 7,172) |
| Top-3 accuracy | 100% |
| Macro precision / recall / F1 | 0.9998 / 0.9998 / 0.9998 |
| Weighted precision / recall / F1 | 0.9999 / 0.9999 / 0.9999 |
| Errors | 1 |
| Mean confidence on correct predictions | 99.96% |

For comparison, the nearest-neighbor lookup from Phase 2 scored 82.3% on test images, and the plain CNN 93.8%.

```{figure} figures/confusion_matrix.png
:name: fig-cm
:width: 85%

Normalized confusion matrix of the final model on the test set. Numbers are percentages of each true letter.
```

The confusion matrix is a clean diagonal. Every letter has precision and recall of 1.0, except T (recall 0.996, one of 248 test images missed) and X (precision 0.996, one wrong prediction). The full per-letter report is in `results/classification_report.txt`.

```{figure} figures/misclassified.png
:name: fig-error
:width: 100%

The only error: a T predicted as X. Beside it, a training T and a training X, and the model's top-3 probabilities.
```

The single error is a close call (X 52%, T 48%), and the mix-up is understandable. In this photo the hand is tilted so that the index finger points up and to the right and looks curled, which is the defining feature of X. There is a second similarity: this test image has the same dark band on its left edge as the training X shown beside it. We cannot tell from one image whether the background influenced the prediction, but Section 7 shows the network does pay attention to background regions.

With one error, the final model's confusion matrix cannot tell us which letters are hard. Section 6 uses the plain CNN, which made several hundred errors, for that.

## 6. Which letters are hard, and where the model breaks

### Errors of the plain CNN

To see which letters are hard to tell apart, we retrained the plain CNN from the ablation (same seed; it reproduced the original run exactly: 93.80%, 445 errors) and analyzed its mistakes.

```{figure} figures/confusion_plain.png
:name: fig-cm-plain
:width: 85%

Confusion matrix of the plain CNN on the test set. Off-diagonal numbers show where it goes wrong.
```

| True letter | Predicted as | Errors | Share of that letter's test images |
|---|---|---|---|
| T | X | 45 | 18.1% |
| M | S | 40 | 10.2% |
| T | H | 38 | 15.3% |
| Y | S | 38 | 11.4% |
| H | G | 24 | 5.5% |
| U | R | 24 | 9.0% |
| M | N | 21 | 5.3% |
| N | T | 21 | 7.2% |
| Q | M | 21 | 12.8% |
| V | R | 20 | 5.8% |

Most confusions fall into groups of similar hand shapes:

- **Closed fists: M, N, S, T.** All four are a fist; they differ in whether the thumb is tucked under three fingers (M), under two (N), between the index and middle finger (T), or across the front (S). At 28×28 pixels, the thumb's position is a few pixels.
- **Two raised fingers: U, R, V.** U holds two fingers together, V spreads them, and R crosses them. The crossing in R is a detail of one or two pixels. R had the lowest F1 of any letter (0.67).
- **Sideways hands: G, H.** Both point sideways; H extends two fingers and G one.

```{figure} figures/misclassified_plain.png
:name: fig-err-plain
:width: 100%

The plain CNN's six most frequent confusions: a misclassified test image beside a training image of the true and of the predicted letter.
```

The examples show a second cause that a confusion matrix alone hides. The test T in the first row holds the index finger out to the side, while the training T is upright. Sideways, the T looks like an X or an H, the two letters it was most often confused with. The test Y is also held at a different angle from the training Y. Many of the plain model's errors are letters photographed at a different angle in the test session than in the training session. That is exactly what rotation augmentation addresses, and it explains why augmentation helped most on these letters.

```{figure} figures/per_class_compare.png
:name: fig-f1-compare
:width: 95%

Per-letter F1 of the plain CNN (orange) and the final model (blue), sorted by the plain CNN's F1.
```

The final model brings every letter to an F1 of at least 0.998. The largest gains are on R (0.67 → 1.00), T (0.73 → 0.998) and S (0.85 → 1.00).

### Robustness tests

The test set comes from the same kind of photo sessions as the training set. A webcam in a classroom would produce different images: noisier, tilted, lit differently. We simulated three such changes on the test images and measured the final model's accuracy.

```{figure} figures/robustness.png
:name: fig-robust
:width: 100%

Final model accuracy on test images that were rotated, given Gaussian noise, or brightened/darkened.
```

| Change | Mild | Moderate | Strong |
|---|---|---|---|
| Rotation | 10°: 99.8% | 20°: 98.8% | 30°: 82.2%, 45°: 23.1% |
| Gaussian noise (σ on a 0–1 scale) | 0.05: 87.2% | 0.10: 37.3% | 0.20: 11.1%, 0.30: 5.8% |
| Brightness shift | ±0.15: 99.8–99.9% | | ±0.3: 96.2–96.8% |

- Brightness barely matters, probably because the dataset already contains a range of lighting.
- Rotation is handled up to 20°, a little beyond the ±12° the model saw in training, and then accuracy collapses.
- Noise is the real weakness. Noise with σ = 0.05, which is a light grain, costs 13 points, and at σ = 0.10 the model gets only about a third of the images right. The dataset's images are clean and smooth, so the network never learned to ignore pixel-level noise. Webcam images, especially in poor light, are noisy.

### A follow-up: training with noise

The noise result suggested an obvious fix: add noise to the training images so the network learns to ignore it. We retrained the final configuration for the same 30 epochs, with one change: each training image also received Gaussian noise with a standard deviation drawn at random between 0 and 0.1.

This experiment is post-hoc. We designed it after seeing the robustness results on the test set, and evaluated it on the same test set. Its numbers are therefore more optimistic than those of the final model, which was fixed before any test result was seen. We report it to show that the weakness can be fixed, and the final model stays the official result of this project.

```{figure} figures/robustness_compare.png
:name: fig-robust-compare
:width: 100%

Robustness of the final model (blue) and the same configuration trained with noise augmentation (green).
```

| Test condition | Final model | + Noise augmentation |
|---|---|---|
| Clean test images | 99.99% | 100% |
| Noise σ = 0.05 | 87.2% | 99.99% |
| Noise σ = 0.10 | 37.3% | 99.5% |
| Noise σ = 0.20 | 11.1% | 74.7% |
| Noise σ = 0.30 | 5.8% | 29.9% |
| Rotation 30° | 82.2% | 79.2% |
| Rotation 45° | 23.1% | 24.2% |
| Brightness ±0.3 | 96.2–96.8% | 96.0–97.1% |

Within the noise range it was trained on (σ up to 0.1), the new model is almost unaffected, and it degrades more gently beyond that range. Clean accuracy did not suffer: it made no errors on the 7,172 clean test images. Rotation and brightness robustness did not change, which is what we would expect: noise augmentation teaches the network to ignore noise, not tilt. Robustness to larger rotations would need wider rotation augmentation. Each augmentation buys robustness only to the variation it simulates, so a real application should augment for every kind of variation a real camera will produce.

## 7. What the network learned

```{figure} figures/feature_maps.png
:name: fig-fmaps
:width: 100%

Outputs of the most active channels after each convolution block, for one test image of V.
```

The first block behaves like a set of edge detectors. Each channel responds to edges at a particular orientation: channels 28 and 7 light up along the diagonal edges of the fingers, and channel 1 responds to the hand's outline against the background. The second block works at half the resolution (14×14) and responds to larger structures, such as the tip of the V's right finger (channel 43). One of the most active channels in block 2 (channel 18) responds mainly to the dark band along the left edge of the image, which is background, not hand. This is the layered feature learning described in Phase 1, visible in a trained network.

```{figure} figures/conv1_filters.png
:name: fig-filters
:width: 70%

All 32 first-layer filters. Red weights respond to bright pixels, blue to dark ones.
```

```{figure} figures/saliency.png
:name: fig-saliency
:width: 100%

SmoothGrad saliency maps {cite}`smilkov2017smoothgrad`, a refinement of gradient saliency {cite}`simonyan2014saliency`: the gradient of the predicted class score with respect to each pixel, averaged over 32 slightly noisy copies of the image. Bright pixels are the ones that would most change the prediction.
```

The saliency maps show something we did not expect. For B and E the network focuses on the hand, where the fingers and thumb are. For L, V and Y, much of the brightest area is background next to the fingers: the empty space above the L's index finger, the gaps around the V, the area left of the Y. Part of this makes sense. The shape of the background around a hand is the hand's silhouette, and silhouettes are informative. But it also means the network may be using details of the backgrounds in this dataset's photos. Those details would change in a different room, and the model's accuracy could drop with them. Saliency maps are noisy and are not proof, but together with the background similarity in the one test error, this is a warning sign about how far the 99.99% would carry outside this dataset.

## 8. Discussion

### What the results show

- A small CNN (875,128 parameters, 25 minutes of CPU training) classifies the 24 static fingerspelling letters in this dataset almost perfectly: 99.99% test accuracy, 1 error in 7,172 images.
- The improvement over a plain CNN came from regularization, not from a bigger network. Each of batch normalization, dropout and augmentation added test accuracy, and together they took the plain CNN's 445 test errors down to 34 in 8 epochs, then to 1 with 30 epochs of training.
- The robustness tests show that the near-perfect score holds only for images like the dataset's. The model is fragile to noise and to large rotations.

### Challenges

| Challenge | What we did |
|---|---|
| Validation images are near-copies of training images (Phase 2) | Measured it; fixed the final configuration in advance; used validation loss, not accuracy; reported test results separately |
| Validation loss preferred the worse model (Section 2) | Kept the configuration chosen on domain grounds, and reported the conflict instead of hiding it |
| Only one test error, so no error analysis on the final model | Analyzed the plain CNN's errors instead (Section 6) |
| Slow and unpredictable CPU training (battery throttling, possible denormals) | Flush-to-zero setting, shorter experiments, timing logged per epoch |

### Possible improvements

1. **Data from Filipino signers.** The In-The-Wild FSL Alphabet Dataset (8,100 images, 100 participants, 27 classes) {cite}`inthewild_fsl` would replace the American stand-in and, with its many participants, would allow a validation split by signer, which fixes the near-duplicate problem at the source.
2. **Wider augmentation.** Larger rotations, noise, blur and background replacement would target the weaknesses found in Section 6. Section 6 tests the noise part of this.
3. **Several seeds per experiment.** All our comparisons use one run each. The learning-rate result in particular needs repeats before we believe it.
4. **Hand detection first.** A real application would first locate the hand in a webcam frame (for example with a hand-landmark model) and crop it, so the classifier sees less background.
5. **Motion letters and Filipino letters.** J, Z, Ñ and NG need movement or are missing from the data. A sequence model (an LSTM or a small transformer over video frames or hand landmarks) would be needed.

## 9. Progress this phase

**Done.** Ablation study (4 runs), learning-rate study (3 runs), final 30-epoch model, test evaluation, robustness tests, error analysis, interpretability figures, and the noise-augmentation follow-up.

**Next phase.** Write the final report and prepare the presentation.
