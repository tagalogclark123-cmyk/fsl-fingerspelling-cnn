# Reading Hands

**Recognizing Filipino Sign Language fingerspelling with a convolutional neural network**

*Deep Learning Final Project, Group 2, December 2026*

**Group 2:** Clark James Tagalog, Arcel Joy Bacuetes, Althea Jade Panilag, Edrian Jugan, Zynea Elizabeth Balistoy

```{figure} pages/figures/sample_grid.png
:width: 80%

The 24 static letters of the manual alphabet, one training image each.
```

## The project in brief

Republic Act No. 11106 made Filipino Sign Language (FSL) the national sign language of the Filipino Deaf, but there are far too few interpreters for the law's promise of access. This case study takes one small, well-defined piece of the problem: recognizing a single fingerspelled letter from a photo of a hand.

We trained a CNN in PyTorch on Sign Language MNIST, 34,627 grayscale images of the 24 static letters of the manual alphabet (A to Y without J). FSL's manual alphabet derives from the American one, so we use this dataset as a stand-in for FSL data and say so throughout.

| | Result |
|---|---|
| Test accuracy | **99.99%** (1 error in 7,172 images) |
| Macro F1 | 0.9998 |
| Model | VGG-style CNN, 875,128 parameters |
| Training | 30 epochs, 25 minutes on a laptop CPU |
| Baselines | Nearest-neighbor lookup 82.3%; same CNN without regularization 93.8% |

The headline number comes with three findings that matter as much:

1. **The validation set is misleading.** 95.9% of validation images have a near-copy in the training set, so every model we trained scored 100% on validation. Only the separately photographed test set could tell models apart ([Phase 2](pages/phase2_data.md)).
2. **Regularization made the difference.** Batch normalization, dropout and augmentation each raised test accuracy, cutting errors from 445 to 34 at equal training time ([Phase 4](pages/phase4_results.md)).
3. **The model is fragile outside the dataset.** Accuracy falls to 37% with moderate image noise and to 23% at a 45° tilt, and saliency maps show the network partly looks at the background. Retraining with noise augmentation brought the noisy-image accuracy back to 99.5%, but did nothing for rotation ([Phase 4](pages/phase4_results.md)).

## How this book is organized

| Section | Contents |
|---|---|
| [Phase 1: Proposal](pages/phase1_proposal.md) | Problem, background, objectives, plan |
| [Phase 2: Data](pages/phase2_data.md) | Dataset, exploration, preprocessing, the near-duplicate problem |
| [Phase 3: Model](pages/phase3_model.md) | Architecture, training procedure, first experiments |
| [Phase 4: Results](pages/phase4_results.md) | Ablation, learning rate, test results, errors, robustness, interpretability |
| [Phase 5: Final report](pages/phase5_final_report.md) | The complete case study |
| [Code walkthrough](notebooks/fsl_cnn_walkthrough.ipynb) | Executed notebook: data, model, evaluation |
| [Reproducibility](pages/reproducibility.md) | How to rerun everything |
| [References](pages/references.md) | Datasets, papers, software |

Code repository: <https://github.com/tagalogclark123-cmyk/fsl-fingerspelling-cnn>
