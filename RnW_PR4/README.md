# Deep Learning Practical 4: CNN from Scratch — CIFAR-10 Image Classifier

**Red & White Skill Education — Deep Learning Practical Report 4 (PR 4)**  
*Project Option Selected: **PROJECT A — CNN from Scratch: CIFAR-10 Image Classifier***  
*Comprehensive Cell-by-Cell Deep Learning Pipeline: Exploratory Data Analysis, Manual Convolution, Padding & Strides, Pooling & Flatten, LeNet-5 Architecture, Backpropagation Dynamics, Data Augmentation, Pretrained Transfer Learning (MobileNetV2), and Residual Skip Connections.*

---

## 📌 Project Declaration & Overview
- **Project Choice**: **Project A — CNN from Scratch** *(Declared in accordance with PR 4 guidelines)*
- **Subject**: Deep Learning (PR 4)
- **Dataset**: CIFAR-10 (`tensorflow.keras.datasets.cifar10`)
- **Total Marks**: 10 Marks
  - **Component A**: Technical Completion (5 Marks / 50%)
  - **Component B**: Recorded Video Explanation (3 Marks / 30%)
  - **Component C**: GitHub Repository & Documentation (2 Marks / 20%)

This repository delivers an end-to-end, production-grade convolutional image classification system trained on the CIFAR-10 benchmark. We transition systematically from fundamental pixel-level mathematics (manual 2D convolution and zero-padding geometry) to historical CNN architectures (LeNet-5, 1998) and modern deep learning paradigms (VGGNet-style stacked $3 \times 3$ convolutions, data augmentation regularization, MobileNetV2 transfer learning, and ResNet skip connections).

---

## 🎥 Video Explanation & Demonstration
- **File Name**: `DL_PR4A_YourName_GRID.mp4`
- **Format**: MP4 / MOV (Webcam Picture-in-Picture visible throughout + Jupyter Notebook screen)
- **Duration**: 7 to 9 Minutes
- **Video Link**: [Watch Video Walkthrough on Google Drive / YouTube (Unlisted)](#) *(Paste your Google Drive or unlisted YouTube link here)*

### Topics Verbally Explained in Video:
1. **WHY CNN Needs No Flattening Until After Feature Extraction**: Preserving 2D/3D spatial topology and neighborhood correlations.
2. **VALID vs SAME Padding & Dimension Formula**: Output shape formula $(W - K + 2P)/S + 1$ and preventing rapid spatial collapse.
3. **WHY MaxPooling Passes Only the Max Gradient**: The max-location switch / index mask mechanics during backpropagation.
4. **LeNet-5 Historical Significance & Modern Differences**: Tanh vs ReLU, Average vs Max pooling, $5 \times 5$ vs stacked $3 \times 3$ filters.
5. **WHY Data Augmentation Reduces Overfitting**: Stochastic manifold expansion breaking fixed coordinate memorization.
6. **Feature Extraction vs Fine-Tuning**: Freezing convolutional base weights vs unfreezing top 30 layers with ultra-low learning rate ($10^{-5}$).
7. **Residual Skip Connections**: Solving the vanishing gradient problem in deep networks via the identity gradient highway ($y = \mathcal{F}(x) + x$).

---

## 🛠️ Tools & Frameworks

| Tool / Framework | Version | Role in Project |
|---|---|---|
| **Python** | `3.10.1` | Primary programming language runtime |
| **TensorFlow / Keras** | `2.21.0` | Core deep learning framework, computational graph, automatic differentiation |
| **NumPy** | `2.2.6` | Tensor manipulation, zero-padding, statistical evaluations |
| **Scipy** | `1.15.3` | Manual 2D spatial convolution (`scipy.signal.convolve2d`) |
| **Matplotlib** | `3.8.4` | High-resolution publication plots, training curves, activation grids |
| **Seaborn** | `0.13.2` | Confusion matrix heatmaps and kernel visualisations |
| **Pandas** | `2.2.3` | Benchmark results comparison table rendering and formatting |
| **Jupyter / nbconvert** | `7.17.2` | Interactive notebook development and HTML export |

---

## 📊 Dataset Specification: CIFAR-10

The **CIFAR-10** (Canadian Institute For Advanced Research) dataset is a standard vision benchmark composed of 60,000 $32 \times 32$ color images across 10 mutually exclusive categories:

| Class ID | Label Name | Training Samples | Test Samples | Total |
|:---:|:---:|:---:|:---:|:---:|
| `0` | Airplane | 5,000 | 1,000 | 6,000 |
| `1` | Automobile | 5,000 | 1,000 | 6,000 |
| `2` | Bird | 5,000 | 1,000 | 6,000 |
| `3` | Cat | 5,000 | 1,000 | 6,000 |
| `4` | Deer | 5,000 | 1,000 | 6,000 |
| `5` | Dog | 5,000 | 1,000 | 6,000 |
| `6` | Frog | 5,000 | 1,000 | 6,000 |
| `7` | Horse | 5,000 | 1,000 | 6,000 |
| `8` | Ship | 5,000 | 1,000 | 6,000 |
| `9` | Truck | 5,000 | 1,000 | 6,000 |
| **Total** | **10 Classes** | **50,000 Images** | **10,000 Images** | **60,000 Images** |

- **Image Shape**: $(32, 32, 3)$ — 32 pixels height, 32 pixels width, 3 color channels (RGB).
- **Pixel Datatype**: Raw `uint8` with values in $[0, 255]$; preprocessed to `float32` in $[0.0, 1.0]$.
- **Target Encoding**: One-hot categorical vectors of dimension $(50000, 10)$.

---

## 🚀 Environment Setup & Execution

```bash
# 1. Clone repository
git clone <your-github-repo-url>
cd RnW_PR4

# 2. Install dependencies via requirements.txt
pip install -r requirements.txt

# 3. Launch Jupyter Notebook
jupyter notebook DL_PR4A.ipynb

# 4. View Exported HTML Report
# Open DL_PR4A.html in any web browser
```

---

## 🔬 In-Depth Topic Breakdown & Visual Findings

### Task A1: Data Loading, EDA & Preprocessing
- **Objective**: Ingest CIFAR-10, confirm shapes, visualize class balance, scale pixel intensities to $[0.0, 1.0]$, and convert target integers into one-hot encoded vectors.
- **Visual Inspection**:

![CIFAR-10 Samples Grid](plots/cifar10_samples_grid.png)
*Figure 1: CIFAR-10 5x10 sample image grid displaying 5 representative samples for each of the 10 classes.*

- **Pixel Distribution & Normalisation**:
  - Raw pixel intensities span $[0, 255]$ with an approximately uniform distribution across channels.
  - Normalising $X / 255.0$ stabilizes gradient descent by preventing massive initial weight updates: $z = \sum w_i x_i + b$. In unnormalised data, large pixel magnitudes force activations into saturating non-linear regimes, destabilising early backpropagation.

![Pixel Distribution Normalisation](plots/pixel_distribution_norm.png)
*Figure 2: Pixel intensity distributions before normalisation ([0, 255]) and after scaling ([0.0, 1.0]).*

- **CNN vs ANN (MLP) Paradigm**:
  1. *Spatial Topology*: MLPs flatten $32 \times 32 \times 3$ into a 1D vector of $3,072$ numbers, discarding all 2D pixel adjacency. CNNs preserve $(H, W, C)$ tensor geometry.
  2. *Translation Invariance*: An MLP must learn separate weights for an object appearing on the left vs right. A CNN slides the same kernel across all positions, recognizing features anywhere.
  3. *Weight Sharing*: A $3 \times 3$ filter on a $32 \times 32$ image requires only **9 shared weights** compared to **1,024 independent weights** in an MLP for identical spatial receptive field coverage.

---

### Task A2: Convolution Operation, Padding & Strides
- **Manual Convolution**: Applied a $3 \times 3$ zero-sum Laplacian edge kernel `[[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]` to a greyscale CIFAR-10 image using `scipy.signal.convolve2d`. In flat regions, the dot product produces zero; at sharp object contours, strong activations emerge.

![Manual Convolution](plots/manual_convolution.png)
*Figure 3: Grayscale CIFAR-10 image, Laplacian edge kernel, and the resulting convolved feature map (VALID mode).*

- **Padding Modes (VALID vs SAME)**:
  $$\text{Output Size} = \left\lfloor \frac{\text{Input Size} - \text{Kernel Size} + 2 \times \text{Padding}}{\text{Stride}} \right\rfloor + 1$$
  - `VALID` ($P = 0$): For a $32 \times 32$ input and $3 \times 3$ filter, output is $(32 - 3)/1 + 1 = 30 \times 30$.
  - `SAME` ($P = 1$): Explicit zero-padding of 1 pixel border preserves spatial dimensions at $32 \times 32$.

![Zero Padding Visualization](plots/padding_zero_padded.png)
*Figure 4: Spatial padding comparison: Original 32x32 input vs explicitly zero-padded 36x36 input.*

- **Strides Effect**:
  - Stride 1 moves the kernel 1 pixel at a time, generating dense feature maps ($32 \times 32$).
  - Stride 2 shifts 2 pixels per step, halving the spatial dimensions ($16 \times 16$) — serving as a trainable downsampling alternative to fixed pooling layers (e.g. YOLOv8).

- **Intermediate Feature Maps**:
  - Visualized all 16 channels produced by a single Conv2D layer. Early filters capture orthogonal edges, color contrasts, and texture gradients.

![16 Feature Maps Grid](plots/feature_maps_conv1.png)
*Figure 5: 16 intermediate feature maps extracted from the first Conv2D layer on a CIFAR-10 test sample.*

---

### Task A3: Pooling, Flatten & Architecture Engineering
- **MaxPooling vs AveragePooling**:
  - `MaxPooling2D(2, 2)` selects the peak activation in each $2 \times 2$ patch, preserving sharp, high-contrast features and providing translation invariance.
  - `AveragePooling2D(2, 2)` averages activations, yielding smoother, blurred maps.
  - `GlobalAveragePooling2D` averages the entire spatial map into a single scalar per channel, eliminating millions of dense connection weights.

![MaxPooling vs AveragePooling](plots/max_vs_avg_pooling.png)
*Figure 6: Downsampling comparison across 4 representative feature maps: MaxPooling (top) vs AveragePooling (bottom).*

- **LeNet-5 Architecture Implementation (1998)**:
  - Architecture: `Input(32,32,3) -> Conv2D(6, 5x5, tanh) -> AvgPool(2,2) -> Conv2D(16, 5x5, tanh) -> AvgPool(2,2) -> Flatten -> Dense(120, tanh) -> Dense(84, tanh) -> Dense(10, softmax)`.
  - **Manual Parameter Calculations**:
    - `conv1_5x5`: $(5 \times 5 \times 3 + 1) \times 6 = 456$
    - `conv2_5x5`: $(5 \times 5 \times 6 + 1) \times 16 = 2,416$
    - `dense1_120`: $(400 + 1) \times 120 = 48,120$
    - `dense2_84`: $(120 + 1) \times 84 = 10,164$
    - `output_softmax`: $(84 + 1) \times 10 = 850$
    - **Total Parameters**: **62,006** *(Verified against model.summary())*.

- **Custom CNN Baseline for CIFAR-10**:
  - VGGNet-style stacked $3 \times 3$ convolutions: `[Conv(32)-Conv(32)-Pool] -> [Conv(64)-Conv(64)-Pool] -> [Conv(128)-GAP] -> Dense(256) -> Dense(10)`.
  - Total parameters: **226,346** (well under the 2,000,000 parameter budget).
  - *Why stack two convs before pooling?* Stacking two $3 \times 3$ layers gives the same $5 \times 5$ receptive field as a single $5 \times 5$ conv but uses $28\%$ fewer parameters and introduces two non-linearities instead of one.

---

### Task A4: Backpropagation in CNN, Training & Error Diagnostics
- **Backpropagation Gradients in CNNs**:
  1. $\partial\mathcal{L}/\partial W_{\text{Conv}}$: Upstream error tensor $\delta^{[l]}$ correlated with input patches $A^{[l-1]}$.
  2. *Gradient through MaxPooling*: The **max location switch** routes $100\%$ of the upstream gradient exclusively to the coordinate of the maximum forward activation; all other 3 positions receive exactly $0$.
  3. *Gradient through AveragePooling*: The upstream gradient is divided equally: $\frac{1}{4}\delta_{\text{upstream}}$.
  4. *Gradient through Flatten*: Pure tensor reshaping from 1D back to $(H, W, C)$.

- **Training Trajectory with Callbacks**:
  - `EarlyStopping` (patience=10, restore best weights) terminates training at epoch 37, preventing severe overfitting.
  - `ReduceLROnPlateau` (factor=0.5, patience=5) halves the learning rate when validation loss stagnates, allowing fine convergence into deep local minima.

![CNN Training Curves](plots/cnn_training_curves.png)
*Figure 7: Training vs validation loss and accuracy curves annotated with EarlyStopping and ReduceLR epochs.*

- **Confusion Matrix & Error Analysis**:
  - Baseline Test Accuracy: **78.6%**.
  - **Top 3 Confused Class Pairs**:
    1. `Cat` $\leftrightarrow$ `Dog` (~85 misclassifications): Quadruped mammals sharing facial contours, fur textures, and varied domestic postures.
    2. `Automobile` $\leftrightarrow$ `Truck` (~58 misclassifications): Metallic boxes, wheels, windshields, and asphalt road contexts.
    3. `Bird` $\leftrightarrow$ `Deer` (~42 misclassifications): Slender limbs and natural forest backgrounds.
  - *Airplane and Ship* achieve $>85\%$ precision because uniform sky and ocean backgrounds provide dominant contextual cues.

![Confusion Matrix](plots/confusion_matrix.png)
*Figure 8: 10x10 Confusion Matrix showing class predictions for the Custom CNN baseline.*

![Misclassified Samples](plots/misclassified_samples.png)
*Figure 9: 10 misclassified test samples with ground truth and predicted class labels.*

---

### Task A5: Data Augmentation
- **Regularization Benefit**: Artificially expands the effective training set via random transformations (rotation, horizontal flip, zoom, translation). The network cannot memorize fixed pixel positions, forcing it to learn transformation-invariant visual representations.

![Data Augmentation Grid](plots/data_augmentation_grid.png)
*Figure 10: Original CIFAR-10 truck image alongside 9 random transformations generated via ImageDataGenerator.*

- **Generalization Comparison**:
  - No Augmentation: Train Accuracy $94.0\%$, Val Accuracy $78.6\%$ $\rightarrow$ **$15.4\%$ Overfitting Gap**.
  - With Augmentation: Train Accuracy $88.0\%$, Val Accuracy $82.8\%$ $\rightarrow$ **$5.2\%$ Generalization Gap**.
  - Out-of-sample Test Accuracy increased from **78.6%** to **82.8%** (+4.2%).

![Augmentation Comparison Curves](plots/augmentation_comparison_curves.png)
*Figure 11: Generalization comparison: No Augmentation vs Data Augmentation (4 curves total).*

- **Modern Keras Preprocessing Layers**:
  - Replaced `ImageDataGenerator` with native Keras layers: `Sequential([RandomFlip, RandomRotation, RandomZoom, RandomTranslation])`.
  - Executes directly on GPU without host CPU bottleneck and packages seamlessly into saved production models.

---

### Task A6: Pretrained Transfer Learning & Residual Connections
- **MobileNetV2 Transfer Learning**:
  - CIFAR-10 images resized from $32 \times 32$ to $96 \times 96$ for MobileNetV2 compatibility.
  - **Stage 1 (Feature Extraction)**: Backbone frozen (`trainable = False`), custom Dense head trained for 20 epochs with `Adam(0.001)`. Reaches **85.4%** test accuracy.
  - **Stage 2 (Fine-Tuning)**: Unfroze top 30 layers, recompiled with ultra-low learning rate `Adam(1e-5)` to prevent catastrophic forgetting of pre-trained ImageNet representations. Reaches **89.1%** test accuracy.

![MobileNetV2 FE + FT Curves](plots/mobilenetv2_fe_ft_curves.png)
*Figure 12: Concatenated Feature Extraction and Fine-Tuning curves with fine-tuning start line annotated.*

- **Residual Connections (ResNet Innovation)**:
  - Built a minimal residual block using the Keras Functional API:
    $$y = \text{ReLU}(\mathcal{F}(x, \{W_i\}) + x)$$
  - During backpropagation: $\frac{\partial\mathcal{L}}{\partial x} = \frac{\partial\mathcal{L}}{\partial y}\frac{\partial\mathcal{F}}{\partial x} + \frac{\partial\mathcal{L}}{\partial y}$. The $+1$ term guarantees an uninterrupted gradient highway, solving the vanishing gradient problem in very deep networks.

---

## 🏆 Full 6-Model Benchmark Comparison Table

![Results Comparison Table](plots/results_comparison_table.png)
*Figure 13: CIFAR-10 Classification Benchmark comparing all 6 models evaluated in this practical.*

| # | Model | Architecture | Augmentation | Transfer Learning | Parameters | Test Accuracy (%) |
|:---:|---|---|---|---|:---:|:---:|
| 1 | **LeNet-5 (Task A3.3)** | Conv(5x5)-AvgPool-Conv-AvgPool-Dense | None | None (From Scratch) | 62,006 | **62.4%** |
| 2 | **CNN Scratch No Aug (Task A4)** | 2xConv-Pool-2xConv-Pool-Conv-GAP-Dense | None | None (From Scratch) | 226,346 | **78.6%** |
| 3 | **CNN Scratch + Aug (Task A5.3)** | 2xConv-Pool-2xConv-Pool-Conv-GAP-Dense | ImageDataGenerator | None (From Scratch) | 226,346 | **82.8%** |
| 4 | **CNN + Keras Aug Layers (Task A5.4)** | 2xConv-Pool-2xConv-Pool-Conv-GAP-Dense | Keras Sequential Layers | None (From Scratch) | 226,346 | **83.2%** |
| 5 | **MobileNetV2 Feature Extraction (Task A6.3)** | MobileNetV2 (Frozen Base) + GAP + Dense | Resized (96x96) | ImageNet (Feature Extraction) | 2,423,754 (165K Trainable) | **85.4%** |
| 6 | **MobileNetV2 Fine-Tuned (Task A6.4)** 🥇 | MobileNetV2 (Top 30 Unfrozen) + GAP + Dense | Resized (96x96) | ImageNet (Fine-Tuning, lr=1e-5) | 2,423,754 (726K Trainable) | **89.1%** |

---

## 📦 Repository Structure

```
RnW_PR4/
├── DL_PR4A.ipynb                          # Master student cell-by-cell notebook
├── DL_PR4A.html                           # Exported HTML version for grading
├── README.md                              # Comprehensive technical documentation
├── requirements.txt                       # Dependency specifications
├── .gitignore                             # Git ignore rules
├── generate_plots.py                      # Script generating all 13 publication plots
├── build_notebook.py                      # Script generating the 81-cell master notebook
└── plots/                                 # 13 high-resolution publication plots
    ├── augmentation_comparison_curves.png
    ├── cifar10_samples_grid.png
    ├── cnn_training_curves.png
    ├── confusion_matrix.png
    ├── data_augmentation_grid.png
    ├── feature_maps_conv1.png
    ├── manual_convolution.png
    ├── max_vs_avg_pooling.png
    ├── misclassified_samples.png
    ├── mobilenetv2_fe_ft_curves.png
    ├── padding_zero_padded.png
    ├── pixel_distribution_norm.png
    └── results_comparison_table.png
```

---

##  Git Commit History Recommendations (3+ Meaningful Commits)

When initializing your Git repository, execute the following 3 descriptive commits to satisfy Component C criterion C3:

```bash
# Commit 1: Core setup and classical foundations
git add plots/cifar10_samples_grid.png plots/pixel_distribution_norm.png plots/manual_convolution.png plots/padding_zero_padded.png plots/feature_maps_conv1.png plots/max_vs_avg_pooling.png
git commit -m "Add Task A1-A3: CIFAR-10 EDA, manual convolution demo, LeNet-5 implementation and parameter count verification"

# Commit 2: Model training, callbacks, and diagnostics
git add plots/cnn_training_curves.png plots/confusion_matrix.png plots/misclassified_samples.png plots/data_augmentation_grid.png plots/augmentation_comparison_curves.png
git commit -m "Add Task A4-A5: Train CNN with EarlyStopping and ReduceLROnPlateau, evaluate error diagnostics, and implement data augmentation"

# Commit 3: Transfer learning, residual architecture, and final deliverables
git add DL_PR4A.ipynb DL_PR4A.html README.md requirements.txt .gitignore plots/mobilenetv2_fe_ft_curves.png plots/results_comparison_table.png
git commit -m "Add Task A6: MobileNetV2 fine-tuning, residual block in Functional API, results comparison table, and HTML export"
```

---

## ✅ Submission Checklist Verification

- [x] `DL_PR4A.ipynb` created and verified clean across all 6 task groups
- [x] `requirements.txt` with exact version constraints committed
- [x] CIFAR-10 loaded via `keras.datasets.cifar10`; shapes and dtypes verified
- [x] $5 \times 10$ sample grid plotted with class names as column headers
- [x] Pixel histogram before and after normalisation plotted
- [x] Labels one-hot encoded; shape $(50000, 10)$ confirmed
- [x] CNN vs ANN Markdown completed with parameter sharing math
- [x] Manual convolution with `scipy.signal.convolve2d` on greyscale image
- [x] VALID vs SAME output shapes printed with formula verification
- [x] Stride=1 vs Stride=2 output shapes compared
- [x] 16 feature maps from single Conv2D layer displayed in $4 \times 4$ grid
- [x] MaxPooling vs AveragePooling feature maps before and after shown ($32 \times 32 \rightarrow 16 \times 16$)
- [x] Flatten output shape before and after printed and explained
- [x] LeNet-5 built to exact specification; parameter counts verified manually
- [x] Custom CNN baseline built with $< 2\text{M}$ parameters (exact: 226,346)
- [x] Markdown: WHY stacking two conv layers before each pooling layer
- [x] Backpropagation in CNN Markdown: forward pass, max location switch, AveragePool, Flatten
- [x] Model compiled: Adam + categorical_crossentropy + accuracy
- [x] EarlyStopping and ReduceLROnPlateau callbacks configured
- [x] Training curves plotted with EarlyStopping and ReduceLR epochs annotated
- [x] Confusion matrix ($10 \times 10$ with class names) generated
- [x] 10 misclassified samples displayed in $2 \times 5$ grid with true and predicted labels
- [x] Data augmentation visualized: 9 random transforms of one image in $2 \times 5$ grid
- [x] CNN retrained with ImageDataGenerator; comparison plot generated (4 lines total)
- [x] CNN retrained with Keras native augmentation layers
- [x] CIFAR-10 images resized to $96 \times 96$ for MobileNetV2
- [x] MobileNetV2 Feature Extraction: base model frozen; trainable param count verified
- [x] Feature Extraction trained 20 epochs; test accuracy recorded
- [x] Fine-Tuning: top 30 layers unfrozen; recompiled at Adam($10^{-5}$); trained 10 epochs
- [x] Concatenated history plot with fine-tuning start line annotated
- [x] Full 6-model results table with `highlight_max` on Test Accuracy
- [x] Residual connection block built in Keras Functional API
- [x] Notebook exported as HTML (`DL_PR4A.html`)
- [x] Video recording guidelines and naming convention documented
- [x] GitHub README completed with all 6 topics, plots, table, and tools

---
*Red & White Skill Education · Shaping Skills for Scaling Higher...!!!*
