# CycleGAN for Unpaired Sketch ↔ Photo Translation

This project presents a complete implementation of **CycleGAN** using **PyTorch** for unpaired image-to-image translation between sketches and real photographs.
The model learns bidirectional mappings between two visual domains without requiring paired training samples.

The system is capable of:

* Translating sketches into realistic photos
* Translating photos into sketch-style representations
* Preserving structural consistency through cycle reconstruction
* Learning visual style transfer using adversarial training

The implementation was developed entirely using custom PyTorch modules and trained on GPU using the Kaggle environment.

---

# Project Goal

Traditional image translation models require paired datasets where each input image has an exact matching target image. In many real-world scenarios, such paired data is difficult or expensive to collect.

CycleGAN solves this problem by learning from **unpaired datasets**.

This project focuses on:

* Sketch → Photo translation
* Photo → Sketch translation
* Structure preservation
* Unpaired domain adaptation

The model learns visual relationships between two domains using adversarial learning and cycle consistency constraints.

---

# What is CycleGAN?

CycleGAN is a Generative Adversarial Network designed for unpaired image translation.

Unlike supervised translation models, CycleGAN does not require aligned input-output image pairs.

The architecture contains:

## Two Generators

* **G_AB** → Converts sketches into photos
* **G_BA** → Converts photos into sketches

## Two Discriminators

* **D_A** → Distinguishes real vs generated sketches
* **D_B** → Distinguishes real vs generated photos

The generators and discriminators compete against each other during training, gradually improving image realism and consistency.

---

# Core Concept: Cycle Consistency

The most important idea behind CycleGAN is **cycle consistency**.

Example:

1. Sketch → Generated Photo
2. Generated Photo → Reconstructed Sketch

The reconstructed sketch should closely resemble the original sketch.

Similarly:

1. Photo → Generated Sketch
2. Generated Sketch → Reconstructed Photo

This constraint forces the model to preserve structural information during translation.

---

# Dataset

The project supports multiple sketch datasets, including:

* TU-Berlin Sketch Dataset
* Sketchy Dataset
* Google QuickDraw Dataset

For training:

* Domain A = Sketch Images
* Domain B = Real Photographs

The datasets are treated as **unpaired**, meaning:

* sketches and photos are sampled independently
* no direct image correspondence is used during training

---

# Data Preprocessing

Before training:

* Images are resized to **128 × 128**
* Pixel values are normalized to **[-1, 1]**
* Separate dataloaders are created for both domains
* Random augmentations are optionally applied

Typical augmentations include:

* Random horizontal flip
* Random crop
* Mild color jitter

---

# Model Architecture

## Generator Network

The generators use a **ResNet-based architecture** optimized for Kaggle GPU limitations.

### Generator Components

* Reflection padding
* Convolution layers
* Instance normalization
* ReLU activations
* Residual blocks
* Upsampling layers
* Tanh output activation

### Configuration

| Component              | Details          |
| ---------------------- | ---------------- |
| Architecture           | ResNet Generator |
| Residual Blocks        | 6                |
| Image Resolution       | 128×128          |
| Translation Directions | Sketch ↔ Photo   |

The generators learn style transformation while preserving image structure.

---

# PatchGAN Discriminator

Instead of classifying the entire image as real or fake, PatchGAN evaluates smaller image patches.

This improves:

* texture realism
* local detail generation
* fine-grained style learning

### Discriminator Features

* Convolutional layers
* Instance normalization
* LeakyReLU activations
* Patch-level classification

PatchGAN helps generate sharper and more visually convincing outputs.

---

# Loss Functions

The training process combines multiple losses.

## 1. Adversarial Loss

Encourages generators to create realistic outputs capable of fooling discriminators.

The project uses:

* Least Squares GAN (LSGAN) loss

LSGAN provides:

* smoother gradients
* more stable training
* reduced mode collapse

---

## 2. Cycle Consistency Loss

Ensures that translations preserve the original image structure.

Example:

Sketch → Photo → Sketch

The reconstructed sketch should remain close to the input sketch.

This is the key mechanism enabling unpaired learning.

---

## 3. Identity Loss

Identity loss prevents unnecessary modifications when images are already in the target domain.

Benefits:

* preserves colors
* maintains structure
* reduces distortion

This improves translation quality significantly.

---

# Training Configuration

The model was trained using:

| Parameter         | Value        |
| ----------------- | ------------ |
| Framework         | PyTorch      |
| Optimizer         | Adam         |
| Learning Rate     | 0.0002       |
| Betas             | (0.5, 0.999) |
| Batch Size        | 4–8          |
| Mixed Precision   | Enabled      |
| Image Size        | 128×128      |
| Checkpoint Saving | Frequent     |

To fit Kaggle GPU memory constraints:

* only subsets of datasets were used
* ResNet blocks were reduced from 9 to 6
* mixed precision training was enabled

---

# Mixed Precision Training

CycleGAN training is memory intensive because:

* two generators are trained simultaneously
* two discriminators are trained simultaneously

To improve efficiency:

* `torch.cuda.amp` was used
* GPU memory consumption was reduced
* training speed improved significantly

This allowed stable training on Kaggle T4 GPUs.

---

# Replay Buffer

A replay image buffer was implemented for discriminator training.

Instead of always using the latest generated images:

* previously generated fake images are reused
* discriminator oscillation is reduced
* adversarial training becomes more stable

This is an important stabilization technique in CycleGAN.

---

# Training Workflow

Each iteration performs:

## Sketch Domain

1. Sketch → Fake Photo
2. Fake Photo → Reconstructed Sketch

## Photo Domain

1. Photo → Fake Sketch
2. Fake Sketch → Reconstructed Photo

Then:

* generator losses are computed
* discriminator losses are updated
* cycle consistency is enforced

---

# Visualization Module

The notebook includes visualization utilities showing:

* Original sketch
* Generated photo
* Original photo
* Generated sketch
* Reconstructed outputs

At least five qualitative examples are displayed during evaluation.

This helps analyze:

* realism
* structural preservation
* translation quality

---

# Evaluation Metrics

The project evaluates reconstruction quality using:

## PSNR (Peak Signal-to-Noise Ratio)

Measures pixel-level reconstruction similarity.

Higher PSNR indicates:

* lower reconstruction error
* better quality preservation

---

## SSIM (Structural Similarity Index)

Measures structural consistency between images.

Higher SSIM indicates:

* better texture preservation
* improved visual similarity

These metrics are mainly computed on cycle-reconstructed outputs.

---

# Hugging Face Deployment

The project is deployed using **Hugging Face Spaces**.

The application allows users to:

* Upload sketches
* Upload photos
* Choose translation direction
* Generate translated outputs in real time

The deployed app demonstrates live CycleGAN inference directly in the browser.

---

# Hugging Face Space Features

The deployed interface supports:

## Sketch → Photo

Convert hand-drawn sketches into realistic images.

## Photo → Sketch

Generate artistic sketch-style outputs from real photos.

## Real-Time Inference

Fast image translation directly through the web interface.

## Interactive UI

Simple and user-friendly deployment for demonstrations.

---

# Project Structure

```bash
├── notebooks/
│   └── cyclegan_training.ipynb
│
├── models/
│   ├── generator.py
│   ├── discriminator.py
│   └── blocks.py
│
├── checkpoints/
│   ├── G_AB.pth
│   ├── G_BA.pth
│   ├── D_A.pth
│   └── D_B.pth
│
├── outputs/
│   ├── generated_samples/
│   ├── reconstruction_results/
│   └── training_curves/
│
├── app.py
├── requirements.txt
└── README.md
```

---

# Running the Project

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Training Notebook

```bash
jupyter notebook
```

Open the notebook and execute all cells sequentially.

---

## Run the Hugging Face App Locally

```bash
python app.py
```

OR

```bash
streamlit run app.py
```

(depending on implementation)

---

# Training Outputs

The project generates:

* Generator loss curves
* Discriminator loss curves
* Cycle consistency loss plots
* Sample translated images
* Reconstruction comparisons
* Evaluation metrics

These outputs help monitor:

* convergence
* stability
* translation quality

---

# Challenges Faced

Implementing CycleGAN from scratch involved several challenges.

## Unstable GAN Training

Balancing generators and discriminators required careful tuning.

## High GPU Memory Usage

Training four networks simultaneously is computationally expensive.

## Maintaining Structure

Without cycle consistency, translations can lose important content.

## Domain Balance

Both translation directions must learn equally well.

Despite these challenges, the final model successfully learned visually meaningful domain mappings.

---

# Key Learnings

This project provided practical experience with:

* GAN architectures
* CycleGAN training
* Unpaired image translation
* Domain adaptation
* Adversarial learning
* PatchGAN discriminators
* Residual networks
* Mixed precision training
* Hugging Face deployment

Most importantly, implementing the architecture manually helped build a deeper understanding of generative image translation systems.

---

# Future Improvements

Possible extensions include:

* Attention-based generators
* Higher resolution translation
* Faster inference pipelines
* Multi-domain translation
* Style-guided translation
* Improved perceptual losses
* Distributed training
* Diffusion-based translation models

---

# Technologies Used

* Python
* PyTorch
* Torchvision
* NumPy
* Matplotlib
* Hugging Face Spaces
* Pillow
* scikit-image

---

# Final Thoughts

CycleGAN is one of the most influential architectures in image-to-image translation because it enables learning without paired supervision.

This project successfully demonstrated:

* sketch-to-photo translation
* photo-to-sketch generation
* cycle reconstruction
* adversarial training
* structural preservation

through a complete custom PyTorch implementation.

The project combines deep learning, computer vision, adversarial learning, and deployment into a full end-to-end generative AI pipeline.

---
