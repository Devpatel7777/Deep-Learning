# CNN from Scratch – CIFAR-10 Image Classification

**Deep Learning | Convolutional Neural Networks | Computer Vision | Transfer Learning**

A practical deep learning project exploring CNN architecture design, convolution operations, pooling techniques, model optimization, data augmentation, transfer learning, and residual connections using the CIFAR-10 image dataset.

---

## Project Overview

This project explores the fundamentals and advanced concepts of Convolutional Neural Networks (CNNs) through a multi-stage image classification workflow.

The project uses the CIFAR-10 dataset, which contains 60,000 color images across 10 object categories. Each image has a resolution of 32 × 32 pixels with three RGB color channels.

Starting with dataset loading and preprocessing, the project gradually explores how convolution filters extract visual features, how padding and strides control feature-map dimensions, and how pooling reduces spatial information.

Different CNN architectures are then constructed and compared, including the classic LeNet-5 architecture and a custom deep CNN using Batch Normalization, Dropout, and Global Average Pooling.

The project also covers backpropagation concepts, optimizer configuration, learning-rate scheduling, data augmentation, MobileNetV2 transfer learning, and ResNet-style residual connections.

The primary objective is to understand how different deep learning techniques affect image classification performance, model complexity, and generalization.

## Project Objectives

- Load and explore the CIFAR-10 dataset.
- Understand image dimensions, labels, and pixel distributions.
- Normalize image pixel values.
- Convert integer labels into one-hot encoded vectors.
- Understand the difference between ANN and CNN architectures.
- Perform manual convolution using Sobel filters.
- Understand VALID and SAME padding.
- Analyze the effect of convolution strides.
- Visualize CNN feature maps.
- Compare Max Pooling and Average Pooling.
- Understand Flatten and Global Average Pooling.
- Implement LeNet-5 architecture.
- Build a custom deep CNN architecture.
- Understand backpropagation and optimization.
- Configure Adam optimizer and training callbacks.
- Analyze training and validation learning curves.
- Understand confusion matrices and classification errors.
- Implement image data augmentation.
- Explore MobileNetV2 transfer learning.
- Build a ResNet-style residual block.
- Compare different model architectures and benchmark values.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | CNN architecture and model building |
| NumPy | Numerical and array operations |
| Matplotlib | Data visualization and plotting |
| Pandas | Model comparison tables |
| SciPy | Manual 2D convolution |
| Seaborn | Confusion matrix visualization |
| Jupyter Notebook | Interactive development environment |

## Dataset – CIFAR-10

The project uses the CIFAR-10 dataset through the TensorFlow Keras dataset API.

**Dataset loading:**

```python
from tensorflow.keras.datasets import cifar10

(X_train, y_train), (X_test, y_test) = cifar10.load_data()
```

### Dataset Information

| Property | Description |
|---|---|
| Dataset | CIFAR-10 |
| Total Images | 60,000 |
| Training Images | 50,000 |
| Testing Images | 10,000 |
| Image Size | 32 × 32 |
| Color Channels | 3 (RGB) |
| Data Type | uint8 |
| Pixel Range | 0–255 |
| Number of Classes | 10 |

### CIFAR-10 Classes

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

The dataset is automatically downloaded through Keras when `cifar10.load_data()` is executed for the first time.

---

# Project Workflow

## A1. Data Loading, EDA & Preprocessing

This section focuses on understanding the dataset structure and preparing image data for CNN operations.

### Implementations

- Load CIFAR-10 training and testing datasets.
- Inspect image shapes and label dimensions.
- Check unique class labels.
- Identify pixel data types and intensity ranges.
- Visualize five sample images from each class.
- Analyze pixel intensity distributions.
- Normalize image values.
- Apply one-hot encoding to class labels.
- Understand CNN versus ANN architecture.

### Image Normalization

Original pixel values range from 0 to 255.

The project converts them into floating-point values between 0 and 1.

```python
X_train_norm = X_train.astype('float32') / 255.0
X_test_norm = X_test.astype('float32') / 255.0
```

### Label Encoding

Integer class labels are converted into ten-dimensional one-hot vectors.

```python
from tensorflow.keras.utils import to_categorical

y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)
```

### Key Concepts

- Exploratory Data Analysis
- Image Normalization
- One-Hot Encoding
- Pixel Distribution
- CNN versus ANN
- Spatial Information Preservation

---

## A2. Convolution Operation, Padding & Strides

This section explains how convolution operations extract visual patterns and how convolution parameters affect the output feature-map dimensions.

### A2.1 – Manual Convolution

Horizontal and vertical Sobel filters are applied to a grayscale CIFAR-10 sample using `scipy.signal.convolve2d()`.

Two 3 × 3 kernels are used:

**Horizontal Sobel Kernel**

```python
sobel_h = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
])
```

**Vertical Sobel Kernel**

```python
sobel_v = np.array([
    [-1,  0,  1],
    [-2,  0,  2],
    [-1,  0,  1]
])
```

The experiment demonstrates how convolution filters identify directional edges and boundaries.

### A2.2 – Padding: VALID vs SAME

The project compares two convolution padding strategies.

| Padding | Input Shape | Output Shape |
|---|---|---|
| VALID | 32 × 32 × 3 | 30 × 30 × 16 |
| SAME | 32 × 32 × 3 | 32 × 32 × 16 |

- VALID does not add padding and reduces spatial dimensions.
- SAME uses padding to preserve spatial dimensions for stride 1.

### A2.3 – Strides

The project compares stride 1 and stride 2.

| Stride | Output Shape |
|---|---|
| 1 | 32 × 32 × 16 |
| 2 | 16 × 16 × 16 |

Stride 1 maintains spatial resolution, whereas stride 2 reduces the feature-map dimensions.

### A2.4 – Feature Map Visualization

The project visualizes 16 feature maps generated from the first Conv2D layer using a sample CIFAR-10 image.

This helps understand how convolution layers produce multiple feature channels.

The feature maps in this demonstration are generated from the initialized convolution layer, before model training.

### Key Concepts

- Convolution
- Sobel Edge Detection
- Feature Extraction
- Padding
- Strides
- Feature Maps

---

## A3. Pooling, CNN Architecture & Model Building

This section explores different CNN components and constructs two CNN architectures.

### A3.1 – Max Pooling vs Average Pooling

The project compares two pooling techniques using a 2 × 2 pooling window.

| Pooling Type | Function |
|---|---|
| Max Pooling | Selects the maximum value |
| Average Pooling | Calculates the average value |

Both operations reduce the spatial dimensions from 32 × 32 to 16 × 16.

### A3.2 – Flatten vs Global Average Pooling

This experiment demonstrates how Global Average Pooling reduces the number of features passed to the dense classifier.

| Method | Output Nodes |
|---|---:|
| Flatten | 65,536 |
| Global Average Pooling | 64 |

For a Dense layer containing 128 neurons:

- Flatten requires 8,388,608 weights.
- Global Average Pooling requires 8,192 weights.

This demonstrates the reduction in classifier parameters when GAP is used.

### A3.3 – Classic LeNet-5 Architecture

The project constructs a LeNet-5-inspired CNN architecture.

**Architecture:**

```text
Input: 32 × 32 × 3
       |
Conv2D (6 filters, 5 × 5)
       |
Average Pooling
       |
Conv2D (16 filters, 5 × 5)
       |
Average Pooling
       |
Flatten
       |
Dense (120)
       |
Dense (84)
       |
Dense (10, Softmax)
       |
Classification Output
```

The architecture uses Tanh activation functions and Average Pooling.

### A3.4 – Custom Modern Deep CNN

A custom CNN is constructed using modern deep learning components.

**Architecture:**

```text
Input Image
    |
Convolution Block 1
32 Filters + BatchNorm + ReLU
    |
Max Pooling + Dropout (0.2)
    |
Convolution Block 2
64 Filters + BatchNorm + ReLU
    |
Max Pooling + Dropout (0.3)
    |
Convolution Block 3
128 Filters + BatchNorm + ReLU
    |
Global Average Pooling
    |
Dense (128)
    |
Dropout (0.4)
    |
Softmax (10 Classes)
```

### A3.5 – Architecture Comparison

The project compares LeNet-5 and the custom CNN based on:

- Filter sizes
- Activation functions
- Pooling techniques
- Regularization
- Classifier architecture
- Parameter counts

The comparison demonstrates how modern CNN design incorporates Batch Normalization, Dropout, smaller convolution filters, and Global Average Pooling.

---

## A4. Backpropagation in CNN & Training

This section explains how a CNN learns by calculating prediction errors and updating model weights.

### A4.1 – Backpropagation Mechanism

The training process involves three important stages.

**1. Forward Pass**

Input images pass through convolution, activation, pooling, and classification layers.

**2. Loss Calculation**

Categorical Crossentropy is used to measure the difference between actual labels and predicted probabilities.

**3. Backward Pass**

Gradients are calculated using the chain rule and used to update model weights through an optimizer.

### A4.2 – Model Compilation & Callbacks

The custom CNN is configured with the Adam optimizer.

```python
custom_cnn.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

Two callbacks are configured:

| Callback | Purpose |
|---|---|
| EarlyStopping | Stops training when validation loss stops improving |
| ReduceLROnPlateau | Reduces learning rate when validation loss stagnates |

### A4.3 – Training and Validation Curves

The notebook includes a pre-recorded training-history series containing:

- Training accuracy
- Validation accuracy
- Training loss
- Validation loss

The displayed history contains 14 epoch entries.

The curves help illustrate the relationship between training performance and validation performance.

### A4.4 – Confusion Matrix & Error Analysis

A normalized confusion matrix is displayed for the ten CIFAR-10 classes.

The notebook also highlights commonly confused class pairs:

| Class Pair | Recorded Error Count |
|---|---:|
| Cat – Dog | 185 |
| Automobile – Truck | 52 |
| Bird – Airplane | 45 |

Ten example images are displayed with true and predicted class labels for error-analysis illustration.

---

## A5. Data Augmentation

Data augmentation increases training-image diversity by applying transformations to existing images.

It helps CNN models learn more general visual features and reduces overfitting.

### A5.1 – Augmentation Techniques

The project configures the following transformations:

| Transformation | Configuration |
|---|---|
| Rotation | 15 degrees |
| Width Shift | 0.1 |
| Height Shift | 0.1 |
| Horizontal Flip | Enabled |
| Zoom | 0.1 |
| Fill Mode | Nearest |

### A5.2 – Image Variations

The notebook displays an original CIFAR-10 image alongside nine manually generated variations using flipping and shifting operations.

### A5.3 – Generalization Comparison

The project provides a baseline-versus-augmented learning-curve comparison.

| Metric | Baseline CNN | Augmented CNN |
|---|---:|---:|
| Training Accuracy | 95.0% | 84.0% |
| Validation Accuracy | 74.8% | 79.2% |
| Generalization Gap | 20.2% | 4.8% |

The comparison illustrates how augmentation can improve validation performance and reduce overfitting.

### A5.4 – Modern Keras Augmentation Layers

The notebook constructs a preprocessing pipeline using:

- RandomFlip
- RandomRotation
- RandomZoom
- RandomTranslation

These layers demonstrate how image augmentation can be incorporated into a Keras model pipeline.

---

## A6. Transfer Learning & Residual Architectures

This section introduces transfer learning using MobileNetV2 and residual connections inspired by ResNet.

### A6.1 – MobileNetV2 Transfer Learning

MobileNetV2 is used as a pretrained feature extractor with ImageNet weights.

Since CIFAR-10 images are 32 × 32 pixels, the input is upsampled to 96 × 96 pixels.

**Architecture:**

```text
CIFAR-10 Input (32 × 32 × 3)
          |
      UpSampling
       (96 × 96)
          |
     MobileNetV2
   Pretrained Weights
          |
 Global Average Pooling
          |
       Dropout
          |
    Dense (10 Classes)
          |
     Softmax Output
```

### A6.2 – Feature Extraction

The pretrained MobileNetV2 base is initially frozen.

The classification head is added on top of the pretrained feature extractor.

### A6.3 – Fine-Tuning Concept

The notebook also presents a reference learning trajectory illustrating two phases:

1. Feature Extraction – Pretrained layers remain frozen.
2. Fine-Tuning – Base layers are unfrozen and adapted using a lower learning rate.

The reference trajectory displays a peak accuracy of 85.6%.

### A6.4 – Six-Model Benchmark Comparison

The notebook presents a comparative leaderboard.

| Model Architecture | Parameters | Accuracy | Loss |
|---|---:|---:|---:|
| Baseline MLP (ANN) | 1.58M | 38.5% | 1.85 |
| LeNet-5 | 60.7K | 58.2% | 1.24 |
| MobileNetV2 (Feature Extraction) | 2.26M | 73.4% | 0.78 |
| Custom Deep CNN | 178.8K | 74.8% | 0.75 |
| Custom CNN + Augmentation | 178.8K | 79.2% | 0.62 |
| MobileNetV2 (Fine-Tuned) | 2.26M | 85.6% | 0.45 |

These are the reference benchmark values recorded in the notebook, not independently reproduced training results.

### A6.5 – Residual Skip Connection

The project implements a ResNet-style residual block using the Keras Functional API.

The residual connection combines the input with the output of the convolutional path.

\[
Y = F(X) + X
\]

The implementation uses:

- Conv2D
- BatchNormalization
- ReLU
- Add

Residual connections provide an alternative gradient path and help train deeper neural networks.

---

## Reference Results Summary

The notebook contains the following reference results:

| Experiment | Recorded Result |
|---|---:|
| Custom CNN Test Accuracy | 74.80% |
| Custom CNN Test Loss | 0.7512 |
| Best Validation Accuracy in History | 74.90% |
| Best Validation Loss in History | 0.7920 |
| Augmented CNN Validation Accuracy | 79.20% |
| MobileNetV2 Fine-Tuning Reference Accuracy | 85.60% |

**Important methodology note:** The current notebook constructs and compiles the CNN models but does not call `model.fit()` or `model.evaluate()`. The training histories, confusion matrix, and benchmark leaderboard are predefined reference values. They are included for educational analysis and should not be interpreted as metrics independently produced by training the models in this notebook.

Similarly, the augmentation pipeline is configured, but the displayed image variations are generated through manual array transformations rather than a completed augmentation-based model training run.

---

## Project Structure

The notebook currently contains the implementation and its inline visual outputs.

A clean GitHub repository can use the following structure:

```text
DL_PR4A/
│
├── DL_PR4A.ipynb
├── README.md
├── requirements.txt
│
└── .gitignore
```

The CIFAR-10 dataset is downloaded automatically using the Keras dataset API. The MobileNetV2 ImageNet weights may also be downloaded automatically when the model is initialized.

Plots are currently displayed inside the Jupyter Notebook rather than exported as separate image files.

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd DL_PR4A
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install numpy matplotlib tensorflow scipy pandas seaborn jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook DL_PR4A.ipynb
```

### 5. Execute the Notebook

Run the notebook cells in sequential order.

Ensure that TensorFlow and its Keras components are installed correctly. An internet connection is required for the initial CIFAR-10 dataset download and, when not cached, the pretrained MobileNetV2 ImageNet weights.

A compatible GPU runtime is optional and can help accelerate future model-training experiments.

---

## Key Learnings

Through this project, the following concepts are explored:

- CIFAR-10 dataset loading and preprocessing.
- Image normalization and label encoding.
- CNN versus ANN architecture.
- Manual convolution and edge detection.
- Padding and stride configuration.
- Feature-map visualization.
- Max Pooling and Average Pooling.
- Flatten and Global Average Pooling.
- LeNet-5 architecture.
- Custom deep CNN architecture.
- Batch Normalization and Dropout.
- Backpropagation and optimization.
- Adam optimizer and training callbacks.
- Confusion matrix and error analysis.
- Image data augmentation.
- MobileNetV2 transfer learning.
- Residual skip connections.
- CNN architecture benchmarking.

## Future Improvements

- Implement complete CNN training using `model.fit()`.
- Evaluate every architecture on the same CIFAR-10 test set.
- Generate confusion matrices from actual predictions.
- Connect ImageDataGenerator directly to model training.
- Perform real MobileNetV2 feature extraction and fine-tuning.
- Implement and train a baseline MLP model.
- Save trained model weights.
- Compare models using precision, recall, F1-score, and accuracy.
- Add reproducible experiment tracking.
- Export all visualizations into a dedicated plots directory.
- Add prediction examples on unseen images.

## Conclusion

This project provides a structured exploration of Convolutional Neural Networks using the CIFAR-10 dataset.

It moves from fundamental image-processing concepts to CNN architecture construction, optimization techniques, data augmentation, transfer learning, and residual learning.

The architecture comparisons demonstrate how convolution, pooling, regularization, and pretrained feature extraction contribute to the design of image classification models.

Overall, the project establishes a practical foundation in **Deep Learning, CNN architecture design, TensorFlow, Keras, and Computer Vision**.

---

## References

- [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Documentation](https://keras.io/)
- [MobileNetV2 Documentation](https://keras.io/api/applications/mobilenet/)
- [SciPy Documentation](https://docs.scipy.org/doc/scipy/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Matplotlib Documentation](https://matplotlib.org/stable/contents.html)
