# Phase 1: Project proposal

## Title

**Reading Hands: Recognizing Filipino Sign Language Fingerspelling with a Convolutional Neural Network**

*Group 2: Clark James Tagalog, Arcel Joy Bacuetes, Althea Jade Panilag, Edrian Jugan, Zynea Elizabeth Balistoy*

## Background

Filipino Sign Language (FSL) is the visual language of the Filipino Deaf community. Republic Act No. 11106, the Filipino Sign Language Act of 2018, declared FSL the national sign language of the Filipino Deaf and the official sign language of government in transactions involving Deaf people. Among other things, the law requires courts and other tribunals to provide an FSL interpreter in proceedings that involve a Deaf person, and it brings broadcasters into providing FSL interpretation of programming {cite}`ra11106`.

A law that requires interpreters does not create them. Qualified FSL interpreters are few, and most hearing Filipinos cannot sign at all. Software that can read signs from a camera will not replace interpreters, but it can help in narrower settings: a learning app that checks whether a student formed a letter correctly, a kiosk that lets a Deaf customer spell out a name, or a first component in a larger translation system.

Fingerspelling is a good place to start. When a signer needs to spell a proper noun, such as a person's name, a barangay, or a brand, they spell it letter by letter with a manual alphabet. FSL's one-handed manual alphabet comes from the American manual alphabet, because American educators shaped Deaf education in the Philippines in the early twentieth century {cite}`wiki_fsl`. Most letters are a single static hand shape, so recognizing one letter is an image classification problem.

### Why deep learning?

Hand shapes are hard to describe with fixed rules. The same letter looks different depending on the person's hand, the angle, the lighting and the background, and some letters differ only in where the thumb sits (A, E, M, N, S and T are all variations of a closed fist). Writing features by hand, such as edge counts or finger contours, breaks easily under these variations.

A convolutional neural network (CNN) learns its own features from labeled examples. The early layers learn edges and blobs, and the later layers combine them into finger and palm shapes. This is the same idea we used in class for the Pokémon and Fashion-MNIST classifiers, applied to a problem with a clear social use. CNNs are also the standard approach for this kind of image recognition, so our results can be compared with published work.

## Problem statement

Given a 28×28 grayscale image of one hand forming a static fingerspelling letter, predict which of the 24 static letters (A to Y, excluding J) it shows.

J and Z are left out because both letters require motion and cannot be captured in a single still image. The Filipino alphabet also has Ñ and NG, which this dataset does not cover. These are discussed as limitations in the final report.

## Objectives

1. Build a CNN in PyTorch that classifies the 24 static fingerspelling letters, and reach at least 95% accuracy on a held-out test set that is never used for any design decision.
2. Measure how much each standard technique adds by running an ablation study: a plain CNN, then batch normalization, then dropout, then data augmentation.
3. Study the effect of the learning rate, a key hyperparameter from the course.
4. Report accuracy, precision, recall and F1 per letter, and use the confusion matrix to find which letters the model mixes up and explain why.
5. Test how well the model holds up under conditions a real camera would introduce (rotation, noise, brightness changes), and state honestly what the results do and do not show about real-world use.

## Dataset (planned)

We will use **Sign Language MNIST**, a public dataset released under the CC0 (public domain) license {cite}`signmnist_kaggle`. It contains 34,627 grayscale images of 28×28 pixels covering the 24 static letters, already divided into a training file (27,455 images) and a test file (7,172 images). The dataset was photographed using the American manual alphabet. Since the static letters of the FSL manual alphabet are derived from it, we use it as a stand-in for FSL fingerspelling and treat the difference as a limitation.

We chose this dataset because it is openly licensed, so we can publish everything; it is the right size to train on a laptop CPU; and it has a fixed test split, which makes our results comparable to other work.

## Planned methodology

| Step | Plan |
|---|---|
| Data | Load the CSV, reshape rows into 28×28 images, scale pixels to [0, 1], keep the official test split aside, and carve a stratified 15% validation split from the training data. |
| Model | A VGG-style CNN with two convolution blocks (32 and 64 filters, 3×3 kernels, max pooling), followed by a fully connected classifier. |
| Training | Cross-entropy loss, Adam optimizer, learning-rate reduction when validation accuracy stalls, early stopping. |
| Experiments | Ablation study and learning-rate study, each run with the same seed and number of epochs. |
| Evaluation | Accuracy, macro and weighted precision/recall/F1, confusion matrix, error analysis, robustness tests. |
| Tools | Python, PyTorch, torchvision, scikit-learn, matplotlib; the report is published with Jupyter Book on GitHub Pages. |

## Timeline

| Phase | Deliverable | Content |
|---|---|---|
| 1 | Proposal | This document: problem, motivation, objectives, plan |
| 2 | Data report | Collection, exploration, preprocessing, split design |
| 3 | Model report | Architecture, baseline and first experiments |
| 4 | Results report | Ablation, tuning, test evaluation, discussion |
| 5 | Final report and presentation | Full case study and 7 to 10 minute presentation |

## Expected impact

If the model works well, it is a starting point for an FSL learning aid: a learner forms a letter in front of a webcam and the app says which letter it sees. A full FSL translator is far beyond this project, since FSL has its own grammar and uses movement, facial expression and space. Our aim is to work through one well-defined piece of the problem carefully and to be clear about how far the result reaches.
