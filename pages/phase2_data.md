# Phase 2: Data collection and preprocessing

This phase covers where the data came from, what it looks like, how we prepared it for training, and one problem with the data that shaped how we read our results in later phases.

## 1. Data collection

### Source

We used **Sign Language MNIST** {cite}`signmnist_kaggle`, downloaded from a Hugging Face mirror that packs the original training and test CSV files into one file with a `datasetType` column {cite}`signmnist_hf`. Both the original and the mirror are released under CC0 1.0 (public domain), so we can publish the data processing code and the results without licensing issues.

The script `src/download_data.py` fetches the file (105 MB) into `data/raw/asl_all.csv`. The raw CSV is not committed to the repository because of its size; anyone can recreate it with one command.

### Format

Each row is one image:

| Column | Meaning |
|---|---|
| `label` | Letter index, 0 = A … 24 = Y. Index 9 (J) never appears, and neither does 25 (Z). |
| `pixel1` … `pixel784` | Grayscale intensity 0–255 of a 28×28 image, row by row |
| `datasetType` | `Train` or `Test`, the official split |

### Checks we ran on the raw file

| Check | Result |
|---|---|
| Rows | 34,627 (27,455 `Train` + 7,172 `Test`) |
| Columns | 786 (label + 784 pixels + split) |
| Classes | 24, labels 0–24 with 9 missing |
| Pixel range | 0 to 255, no missing values |

One small surprise: the split column holds `Train` and `Test` with capital letters. Our first loader compared against lowercase strings and produced an empty training set. We caught it because the smoke test printed `train (0, 28, 28)`, and fixed the loader to compare case-insensitively.

## 2. Exploratory data analysis

### Class balance

```{figure} figures/class_distribution.png
:name: fig-class-dist
:width: 95%

Training images per letter after the validation split.
```

The classes are close to balanced. The smallest class in our training split is E with 813 images and the largest is R with 1,100, a ratio of 1.35. That is mild enough that we did not need class weights or resampling, but we still report macro-averaged F1 (every letter counts equally) next to plain accuracy.

### What the images look like

```{figure} figures/sample_grid.png
:name: fig-samples
:width: 90%

One training image per letter.
```

Each image is a tight crop of one right hand against an indoor background. At 28×28 pixels, fine detail such as the position of the thumb is only a few pixels wide. This matters for the fist-shaped letters A, E, M, N, S and T, which mostly differ in where the thumb rests.

```{figure} figures/mean_images.png
:name: fig-mean
:width: 90%

The average of all training images for each letter.
```

Averaging thousands of photos of different people usually gives a blur. Here, most class averages still look like a clear hand shape. That told us the images within each class are very similar to each other, which led to the analysis in Section 4.

```{figure} figures/pixel_histogram.png
:name: fig-hist
:width: 75%

Distribution of pixel intensities in the training set.
```

Pixel values cover the full 0–255 range with most mass in the middle and upper grays (skin and light walls). No contrast correction was needed beyond scaling.

## 3. Preprocessing

The full pipeline is in `src/data.py`.

1. **Reshape.** Each row of 784 values becomes a 1×28×28 tensor (one channel, since the images are grayscale).
2. **Scale.** Pixel values are divided by 255 so they lie in [0, 1]. Inputs on a small, consistent scale make gradient descent better behaved.
3. **Relabel.** Because label 9 is missing, the raw labels 0–24 are mapped to contiguous class indices 0–23, which is what `nn.CrossEntropyLoss` expects. A lookup table maps them back to letters for reporting.
4. **Split.**
   - The official `Test` rows (7,172) are set aside and used once, at the very end.
   - From the official `Train` rows we take a stratified 15% as a validation set (4,120 images), using a fixed seed of 42. Stratified means each letter keeps the same share in both parts.
   - The remaining 23,335 images are the training set.
5. **Augment (training only).** In Phase 3 we add random affine transforms applied on the fly each time an image is loaded: rotation up to ±12°, shifts up to 10% of the width or height, and scaling between 0.9 and 1.1. These mimic a hand that is slightly tilted, off-center, or nearer or farther from the camera. We do not flip images horizontally, because a mirrored hand shape is a left-handed sign and can change its meaning. Validation and test images are never augmented.

| Split | Images | Used for |
|---|---|---|
| Training | 23,335 | Fitting the weights |
| Validation | 4,120 | Early stopping, learning-rate schedule, choosing between configurations |
| Test | 7,172 | One final evaluation |

## 4. A problem with the data: near-duplicates

The sharp class averages in {numref}`fig-mean` suggested that many images are close copies of each other. If validation images have near-copies in the training set, validation accuracy would be inflated and would tell us little about new images. We checked this directly in `src/duplicates.py`.

For 2,000 random validation images and 2,000 random test images, we found the single closest training image by Euclidean distance over the pixels and expressed it as a root-mean-square (RMS) difference per pixel, on the 0–1 scale.

```{figure} figures/near_duplicates.png
:name: fig-dups
:width: 100%

Left: distance from each validation (blue) and test (orange) image to its closest training image. Right: the median case for each split. The dashed line marks RMS = 0.05.
```

| Measure | Validation | Test |
|---|---|---|
| Median RMS distance to closest training image | 0.016 | 0.087 |
| Share with a near-copy in training (RMS < 0.05) | 95.9% | 12.0% |
| Accuracy of copying the label of the closest training image (1-nearest-neighbor) | 99.8% | 82.3% |

The two splits behave very differently. Almost every validation image has a near-copy in the training set, so a lookup with no learning at all scores 99.8% on validation. The official test images were photographed separately: a typical test image only resembles its closest training image, and the same lookup drops to 82.3%.

We drew three decisions from this:

1. Validation accuracy will hit the ceiling quickly and cannot separate good models from bad ones well. We still use it for every choice we make, because using the test set to choose would leak test information into the model {cite}`kaufman2012leakage`. But we expect small differences in validation accuracy and will not over-read them.
2. The test set is the measure that matters. After the design is fixed, we evaluate on it once.
3. Our baseline to beat is 82.3%, the score of the nearest-neighbor lookup on test images. A CNN that does not clearly beat it has not learned much beyond memorizing pixels.

A better fix would be to split by the person signing, so that no signer appears in both training and validation. The dataset does not record who signed each image, so this was not possible. We list it as a limitation.

## 5. Progress and challenges this phase

**Done.** Dataset downloaded and verified; loader, label mapping and stratified split written and tested; exploratory figures produced; near-duplicate analysis completed.

**Challenges.**
- The capitalization bug in the split column (Section 1), caught by the smoke test.
- Choosing a dataset. We wanted images of Filipino signers. FSL alphabet datasets do exist: the best documented, the In-The-Wild FSL Alphabet Dataset, has 8,100 images of 27 classes from 100 participants {cite}`inthewild_fsl`, but access requires submitting a request form and waiting for approval. Community collections on Roboflow Universe are available right away, but their size, labeling and quality are not documented. We went with Sign Language MNIST so that we could start immediately and publish everything, and we treat its American source as a limitation. Requesting the In-The-Wild dataset is the most direct next step (see the final report).
- The near-duplicate problem, which changed how we plan to judge models.

**Next phase.** Design the CNN, train a first version, and set up the experiment framework.
