# Deep Learning – Comprehensive Practical Implementation

<p align="center">
  <strong>ANN | CNN | RNN | GRU | OpenCV | Transformers | NLP | Computer Vision</strong>
</p>

<p align="center">
  A comprehensive Deep Learning project covering neural networks, classical image processing, handwritten digit recognition, time-series forecasting, and pretrained Transformer-based NLP applications.
</p>

---

## Project Overview

This project demonstrates the practical implementation of fundamental Deep Learning and Computer Vision concepts through five standalone mini-projects executed end-to-end inside [`DL_PR_Final_SET_C.ipynb`](DL_PR_Final_SET_C.ipynb).

It covers an Artificial Neural Network (ANN) for Wine classification, OpenCV image preprocessing and Haar-cascade face detection, a Convolutional Neural Network (CNN) vs ANN baseline for MNIST digit recognition, a Gated Recurrent Unit (GRU) RNN for daily temperature forecasting, pretrained Hugging Face Transformer pipelines for NLP, and a comparative evaluation with written reflection.

The project focuses on clean preprocessing without data leakage, clear architecture design, training curve diagnostics, model comparison against baselines, and practical real-world safeguards.

## Project Modules & Datasets

| Step | Project | Technologies | Dataset Used |
|---|---|---|---|
| 1 | Wine Classification using ANN | TensorFlow, Keras, Scikit-learn | [UCI Wine Recognition](https://archive.ics.uci.edu/dataset/109/wine) (`load_wine`, 178 rows, 13 features, 3 classes) |
| 2 | Image Processing & Face Detection | OpenCV, Scikit-image, NumPy | 4 `skimage.data` images (`astronaut`, `coffee`, `chelsea`, `rocket`) + custom portrait photo |
| 3 | Handwritten Digit Recognition | CNN, ANN, TensorFlow | `tensorflow.keras.datasets.mnist` (20,000 train / 4,000 test, 28×28) |
| 4 | Temperature Forecasting | RNN, GRU, Pandas | [Melbourne Daily Min Temperatures](https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv) (3,650 days, 1981–1990) |
| 5 | Transformer-based NLP Applications | Hugging Face, DistilBERT, DistilGPT-2 | 5 India factual paragraphs, 10 QA pairs (English + Hinglish), 5 masked prompts, 3 generation prompts |
| 6 | Comparison & Reflection | Pandas | Full results summary table & 7-point written reflection inside notebook |

---

## Results Summary

| Step / Topic | Task Type | Key Metric | Measured Result |
|---|---|---|---|
| **1. ANN (Wine)** | Multi-class Classification | Test Accuracy | **97.22%** (`Test Loss: 0.0581`, 35/36 correct) |
| **2. OpenCV (Vision)** | Preprocessing & Detection | Faces Detected (`minNeighbors=5`) | **2 faces** (Astronaut: 1, Portrait: 1; `minNeighbors=2 -> 2` vs `8 -> 1`) |
| **3. CNN vs ANN (MNIST)** | Image Classification | Test Accuracy | **CNN 97.60%** (56,714 params) vs **ANN 95.30%** (109,386 params) |
| **4. RNN / GRU (Temps)** | Time-series Regression | RMSE / MAE (°C) | **GRU 2.216°C / 1.742°C** vs **Naive 2.481°C / 1.953°C** |
| **5. Transformers (NLP)** | Fill-Mask, QA & Generation | QA Accuracy (manual check) | **9 / 10 correct** (Unanswerable: 0.1455, Hinglish: 0.1998) |

---

## 1. Wine Classification using Artificial Neural Network

Developed an ANN model to classify wine samples into three cultivars using chemical analysis features.

**Implementation:**
- Dataset exploration, missing-value check, and statistical analysis (`proline` vs `hue` scale difference).
- Stratified 80:20 train-test split (`random_state=42`).
- Feature scaling using `StandardScaler` fitted strictly on training data.
- One-hot encoding of target labels (`to_categorical`).
- Keras Sequential ANN (`13 -> 16 -> 8 -> 3`), parameter hand-verification (`224` params in layer 1), training for 60 epochs (`batch_size=8`, `validation_split=0.2`).
- Accuracy/loss curves, classification report, 3×3 confusion matrix heatmap, and model saving (`ann_wine_model.h5` during execution).

**Model Architecture:**
- Input Layer: 13 features
- Hidden Layer 1: 16 neurons, ReLU
- Hidden Layer 2: 8 neurons, ReLU
- Output Layer: 3 neurons, Softmax

<badge color="success">Test Accuracy: 97.22%</badge>

---

## 2. OpenCV – Image Processing & Face Detection

Explored classical Computer Vision techniques across five images (`astronaut`, `coffee`, `chelsea`, `rocket` + custom portrait photo).

**Implementation:**
- Image loading (converting RGB `scikit-image` arrays to BGR) and pixel brightness inspection.
- Image resizing to 256 × 256 and BGR-to-HSV conversion.
- Blue colour masking with `cv2.inRange()` and `cv2.bitwise_and()`.
- Morphological noise cleaning via Erosion followed by Dilation (5×5 kernel).
- Sobel X and Sobel Y gradient magnitude edge detection (`5×5` summary grid embedded in the notebook).
- Frontal face detection using Haar Cascade (`haarcascade_frontalface_default.xml`, `scaleFactor=1.1`, `minNeighbors=5`) finding **2 faces** (1 in Astronaut, 1 in Portrait).

**Experiment:** Compared face detection sensitivity on Astronaut with `minNeighbors=2` (**2 detections**, 1 false positive) vs `minNeighbors=8` (**1 clean face**).

---

## 3. Handwritten Digit Recognition using CNN

Built and evaluated a CNN against a dense ANN baseline on the MNIST Handwritten Digits dataset.

**Dataset:**
- Training samples: 20,000 | Testing samples: 4,000
- Image dimensions: 28 × 28 × 1 (normalized to 0–1)
- Classes: Digits 0–9

**CNN Architecture:**
- `Conv2D(16, (3,3), relu)` -> `MaxPooling2D(2,2)`
- `Conv2D(32, (3,3), relu)` -> `MaxPooling2D(2,2)`
- `Flatten` -> `Dense(64, relu)` -> `Dense(10, softmax)` (trained with `EarlyStopping`)

**ANN Baseline:**
- `Flatten` -> `Dense(128, relu)` -> `Dense(64, relu)` -> `Dense(10, softmax)`

### Model Comparison

| Model | Parameters | Test Accuracy |
|---|---:|---:|
| CNN | 56,714 | 97.60% |
| ANN | 109,386 | 95.30% |

The CNN achieved **97.60%** accuracy with **96** misclassifications out of 4,000 (`7->2 [11x]`, `7->3 [9x]`, `5->3 [8x]`) while using roughly half as many parameters as the ANN baseline. Additional visualizations inside the notebook include training curves, confusion matrix, misclassified samples, and all 16 first-layer Conv2D feature maps.

<badge color="success">CNN Test Accuracy: 97.60%</badge>

---

## 4. GRU-Based Temperature Forecasting

Developed a Gated Recurrent Unit (GRU) network to forecast tomorrow's minimum temperature in Melbourne from the previous 30 days.

**Dataset:** Daily Minimum Temperatures in Melbourne (3,650 days, 1981–1990).

**Implementation:**
- Date parsing, numeric type verification (`pd.to_numeric`), missing-value interpolation, full 10-year and 1981 seasonal plots.
- Chronological 80:20 train-test split (no shuffling) and `MinMaxScaler` fitted on training data only.
- Sequence creation (`look_back=30`) reshaped to `(samples, 30, 1)`.
- `GRU(32, tanh)` + `Dense(1)` trained for 15 epochs (`batch_size=32`, `adam`, `mse`), loss visualization, 200-day forecast chart, and comparison against naive persistence (`today = yesterday`).

### Forecasting Performance

| Model | RMSE | MAE |
|---|---:|---:|
| GRU | 2.216°C | 1.742°C |
| Naive Baseline | 2.481°C | 1.953°C |

The GRU model beat the naive persistence baseline by **0.265°C** RMSE on unseen test days.

---

## 5. Transformers – NLP Applications

Explored three pretrained Hugging Face pipelines without additional model fine-tuning.

**A. Fill-Mask Prediction (`distilbert-base-uncased`)**
- Predicted top-3 candidate tokens and probability scores across 5 India-themed `[MASK]` prompts, illustrating probability distribution across multi-answer adjectives vs factual confusion in small models.

**B. Extractive Question Answering (`distilbert-base-cased-distilled-squad`)**
- Evaluated 10 questions across ISRO, Taj Mahal, Indian Railways, UPI, and Mumbai paragraphs, including 1 unanswerable question (`"Who is the current Chief Minister of Maharashtra?"` -> forced span with **0.1455** confidence) and a Hinglish test (`"ISRO ka headquarters kahan hai?"` -> extracted `"Bengaluru, Karnataka"` at **0.1998** confidence vs **0.8802** in English).

**Result:** **9 out of 10** questions matched manually verified ground truth (plotted in a green/red horizontal confidence bar chart).

**C. Text Generation (`distilgpt2`)**
- Generated 2 continuations per prompt across 3 prompts (`max_new_tokens=30`, `do_sample=True`) and compared sampling behaviour at `temperature=0.5` (focused) vs `temperature=1.5` (random/off-topic).

---

## Folder Structure

```text
Deep-Learning/RnW_Final/
├── DL_PR_Final_SET_C.ipynb
└── README.md
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.10 | Core programming |
| TensorFlow & Keras | ANN, CNN, and GRU modeling |
| OpenCV & Scikit-image | Image processing and Haar-cascade face detection |
| NumPy & Pandas | Array math and tabular time-series handling |
| Matplotlib & Seaborn | Training curves, grids, heatmaps, and bar charts |
| Scikit-learn | Preprocessing (`StandardScaler`, `MinMaxScaler`) and metrics |
| Hugging Face Transformers & PyTorch | Pretrained DistilBERT and DistilGPT-2 inference |
| VS Code / Jupyter / Colab | Notebook execution environment |

## Key Learning Outcomes

- Multi-class ANN architecture, feature scaling, and Softmax calibration.
- OpenCV colour-space masking (HSV), morphology, Sobel edges, and Haar sensitivity tuning (`minNeighbors`).
- CNN spatial weight sharing vs dense ANN parameter efficiency and Conv2D feature-map inspection.
- Chronological sequence windowing (`look_back=30`), leakage prevention, and baseline-checked GRU forecasting (RMSE/MAE).
- Practical limits of pretrained extractive QA (unanswerable spans, Hinglish drop) and sampling temperature in GPT text generation.

## Conclusion

This project brings together structured-data neural networks, classical Computer Vision, deep image recognition, sequence forecasting, and modern pretrained Transformers in one reproducible notebook—demonstrating not just working models, but also why preprocessing choices, parameter budgets, baselines, and confidence safeguards matter in real AI systems.

---

## Author

**Dev Patel**

## License

This project is intended for educational, academic, and portfolio purposes.
