# Deep Learning Practical 5 – Sentiment Analysis with RNN, LSTM and GRU

Sentiment classification on the **IMDB 50,000 Movie Reviews** dataset (`IMDB Dataset.csv`), comparing an order-blind Baseline ANN against `SimpleRNN`, `LSTM`, `Stacked LSTM`, and `GRU`.

---

## Project Structure

```text
RnW_PR5/
├── DL_PR5.ipynb              # Complete executed notebook (191 cells, Tasks 1–7)
├── DL_PR5.html               # Standalone HTML export of the executed notebook
├── model_comparison.csv      # Saved evaluation metrics for all 5 models
├── requirements.txt          # Python dependencies
├── .gitignore                # Excludes large raw dataset (IMDB Dataset.csv) and caches
├── README.md
└── plots/                    # 22 generated figures from the notebook run
    ├── length_distribution.png
    ├── length_by_sentiment.png
    ├── baseline_ann_curves.png
    ├── baseline_ann_confusion_matrix.png
    ├── rnn_forward_heatmap.png
    ├── simplernn_curves.png
    ├── simplernn_confusion_matrix.png
    ├── gradient_norms_simple_rnn.png
    ├── accuracy_vs_sequence_length.png
    ├── gradient_clipping_comparison.png
    ├── lstm_curves.png
    ├── lstm_confusion_matrix.png
    ├── gradient_norms_rnn_lstm.png
    ├── stacked_lstm_curves.png
    ├── stacked_lstm_confusion_matrix.png
    ├── gru_curves.png
    ├── gru_confusion_matrix.png
    ├── gradient_norms_all_cells.png
    ├── hidden_unit_accuracy.png
    ├── hidden_unit_parameters.png
    ├── roc_curves.png
    └── accuracy_by_length.png
```

---

## Experimental Setup

- **Dataset:** 50,000 IMDB reviews (`49,582` after removing `418` duplicate rows), stratified `80/20` split (`39,665` train / `9,917` test), `10%` validation split during training.
- **Preprocessing:** Lowercased text, stripped HTML tags, retained letters and apostrophes (`don't`, `wasn't`), kept negation words (`not`, `no`), fitted Keras `Tokenizer` (`VOCAB_SIZE = 10,000`, `<OOV>`) on training data only, and applied `padding="pre"` / `truncating="pre"` with `MAXLEN = 200`, `EMBEDDING_DIM = 32`, `BATCH_SIZE = 256`.

---

## Observed Model Comparison (`model_comparison.csv`)

| Model | Total Params | Recurrent Params | Epochs | Time / Epoch | Test Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stacked LSTM (64 + 32)** | 357,281 | 37,248 | 6 | 61.94 s | **0.8760** | 0.8491 | 0.9156 | **0.8811** | **0.9470** |
| **LSTM (64)** | 344,897 | 24,832 | 4 | 37.26 s | 0.8719 | 0.8374 | **0.9243** | 0.8787 | 0.9424 |
| **GRU (64)** | 338,881 | 18,816 | 5 | 35.11 s | 0.8708 | 0.8622 | 0.8839 | 0.8729 | 0.9404 |
| **Baseline ANN** (`Flatten`) | 729,729 | 0 | 5 | **4.73 s** | 0.8581 | 0.8670 | 0.8473 | 0.8570 | 0.9323 |
| **SimpleRNN (64)** | 326,273 | 6,208 | 5 | 11.67 s | 0.8532 | **0.8811** | 0.8178 | 0.8483 | 0.9272 |

### Review-Length Breakdown (`Short <100`, `Medium 100–250`, `Long >250` words)

| Review Length | SimpleRNN Accuracy | LSTM Accuracy |
| :--- | :---: | :---: |
| **Short (`<100`)** | 0.8834 | 0.8787 |
| **Medium (`100–250`)** | 0.8632 | 0.8825 |
| **Long (`>250`)** | 0.8195 | 0.8475 |

---

## Key Findings

- **Best raw performance:** `Stacked LSTM` achieved the highest accuracy (`0.8760`), F1 (`0.8811`), and ROC-AUC (`0.9470`), at roughly `1.7x` the epoch time of single-layer `LSTM`.
- **Best efficiency trade-off:** `GRU (64)` matched `LSTM (64)` closely (`0.8708` vs `0.8719` accuracy) with ~24% fewer recurrent parameters (`18,816` vs `24,832`) and faster training (`35.11 s/epoch`).
- **Why gated cells win on longer text:** `SimpleRNN` matched `LSTM` on short reviews (`0.8834` vs `0.8787`), but dropped `6.39` points down to `0.8195` on reviews over `250` words while `LSTM` held `0.8475`.
- **Manual verification:** 4-step NumPy RNN forward pass matched Keras `SimpleRNN` (`np.allclose(..., atol=1e-6) == True`).

---

## How to Run

1. Place `IMDB Dataset.csv` in the repository root (`RnW_PR5/`).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open and run `DL_PR5.ipynb` from top to bottom (or open `DL_PR5.html` in a browser to view the executed outputs and plots directly).




# 🎬 Movie Review Sentiment Analysis using Deep Learning

A Deep Learning project that performs **Sentiment Analysis on IMDB Movie Reviews** using Artificial Neural Networks (ANN), Simple Recurrent Neural Networks (SimpleRNN), Long Short-Term Memory (LSTM), Stacked LSTM, and Gated Recurrent Units (GRU).

The project focuses on understanding sequential text data, implementing recurrent neural network architectures, analysing gradient behaviour, and comparing model performance for binary sentiment classification.

---

## 📌 Project Overview

Sentiment Analysis is a Natural Language Processing (NLP) task that identifies the emotional polarity of text. In this project, movie reviews are classified into two categories:

- **Positive (1):** Reviews expressing a favourable opinion.
- **Negative (0):** Reviews expressing an unfavourable opinion.

Using the IMDB Movie Reviews Dataset, multiple deep learning architectures are trained and evaluated to determine which model performs best for movie review sentiment classification.

### Objectives

- Perform text preprocessing, tokenization, and sequence padding.
- Understand the working principles of Recurrent Neural Networks.
- Implement a basic RNN forward pass using NumPy.
- Understand Backpropagation Through Time (BPTT).
- Study vanishing and exploding gradient problems.
- Implement and compare SimpleRNN, LSTM, Stacked LSTM, and GRU.
- Evaluate models using standard classification metrics.
- Analyse training performance, computational cost, and prediction errors.

---

## 📂 Repository Structure

```text
RnW_PR5/
│
├── DL_PR5.ipynb
│
├── DL_PR5.html
│
├── README.md
│
├── requirements.txt
│
├── .gitignore
│
├── IMDB Dataset.csv
│
├── model_comparison.csv
│
└── plots/
    ├── length_distribution.png
    ├── length_by_sentiment.png
    ├── accuracy_vs_sequence_length.png
    ├── gradient_clipping_comparison.png
    ├── gradient_norms_rnn_lstm.png
    ├── gradient_norms_all_cells.png
    ├── hidden_unit_accuracy.png
    ├── hidden_unit_parameters.png
    ├── roc_curves.png
    └── model training and evaluation plots
```

### File Description

| File / Folder | Description |
|---|---|
| `DL_PR5.ipynb` | Main Jupyter Notebook containing the complete implementation. |
| `DL_PR5.html` | HTML export of the notebook for easy viewing. |
| `README.md` | Project documentation. |
| `requirements.txt` | Python dependencies required to run the project. |
| `.gitignore` | Specifies files excluded from Git tracking. |
| `IMDB Dataset.csv` | Dataset containing movie reviews and sentiment labels. |
| `model_comparison.csv` | Saved performance comparison of all implemented models. |
| `plots/` | Contains generated graphs and evaluation visualizations. |

---

## 📊 Dataset Description

**Dataset:** IMDB 50K Movie Reviews Dataset

The dataset contains movie reviews with their corresponding sentiment labels.

| Attribute | Details |
|---|---|
| Total Original Reviews | 50,000 |
| Positive Reviews | 25,000 |
| Negative Reviews | 25,000 |
| Original Features | 2 |
| Input Feature | `review` |
| Target Feature | `sentiment` |
| Duplicate Rows Removed | 418 |
| Final Dataset Size | 49,582 |

### Dataset Columns

| Column | Description |
|---|---|
| `review` | Textual movie review. |
| `sentiment` | Sentiment classification (`positive` or `negative`). |

The dataset contains no missing values in the original 50,000 rows.

---

## ⚙️ Technologies & Libraries

The project is implemented using Python and the following libraries:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical operations and manual RNN implementation |
| Pandas | Dataset loading and manipulation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |
| Scikit-learn | Data splitting and model evaluation |
| TensorFlow | Deep learning implementation |
| Keras | Neural network architecture and training |
| Jupyter Notebook | Interactive development environment |

---

## 🔄 Project Workflow

The project is organized into the following tasks.

### 1. Data Loading and Preprocessing

- Load the IMDB dataset using Pandas.
- Inspect dataset dimensions and sentiment distribution.
- Check missing values.
- Remove 418 duplicate rows.
- Convert review text to lowercase.
- Remove HTML tags and punctuation.
- Preserve apostrophes and negation words such as `not` and `no`.
- Analyse review-length distribution.

### 2. Text Tokenization and Padding

- Convert sentiment labels into numerical values.
- Split the dataset into training and testing sets.
- Apply tokenization using the Keras Tokenizer.
- Configure an Out-of-Vocabulary (OOV) token.
- Convert text into numerical sequences.
- Apply pre-padding and pre-truncation.

**Dataset Split:**

| Dataset | Number of Reviews |
|---|---:|
| Training Set | 39,665 |
| Testing Set | 9,917 |
| Total | 49,582 |

An 80:20 stratified train-test split is used with `random_state=42`.

The tokenizer is fitted only on the training data to avoid test-data leakage.

### 3. ANN Baseline Model

A feed-forward Artificial Neural Network is implemented as a baseline model.

**Architecture:**

```text
Input
  |
Embedding Layer
  |
Flatten Layer
  |
Dense Layer (64 neurons, ReLU)
  |
Output Layer (1 neuron, Sigmoid)
```

### 4. RNN Fundamentals and Manual Implementation

This section covers:

- RNN architecture and working principles.
- Hidden state calculations.
- Four types of RNN input-output patterns.
- Manual forward propagation using NumPy.
- Verification of NumPy calculations against Keras.
- RNN parameter-count calculation.
- Comparison between ANN and RNN.

### 5. SimpleRNN Implementation

A Many-to-One SimpleRNN model is implemented for sentiment classification.

Topics covered:

- Hidden state updates.
- Recurrent parameter calculation.
- Model training and evaluation.
- Embedding vector inspection.
- Gradient flow analysis.
- Sequence-length sensitivity.

### 6. Backpropagation Through Time (BPTT)

This section explores the training process of recurrent networks.

Concepts covered:

- Backpropagation Through Time.
- Vanishing Gradient Problem.
- Exploding Gradient Problem.
- Gradient norm analysis.
- Learning-rate sensitivity.
- Gradient clipping using `clipnorm=1.0`.

### 7. LSTM Implementation

Long Short-Term Memory networks are implemented to improve the handling of long-term dependencies.

LSTM components:

- Forget Gate
- Input Gate
- Candidate Cell State
- Output Gate
- Cell State
- Hidden State

A single-layer LSTM and a Stacked LSTM architecture are trained and evaluated.

### 8. GRU Implementation

Gated Recurrent Unit networks are implemented and compared against LSTM and SimpleRNN.

GRU components:

- Update Gate
- Reset Gate
- Candidate Hidden State
- Final Hidden State

The project also compares LSTM and GRU performance using different hidden-unit configurations.

### 9. Model Evaluation and Comparison

All models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- ROC Curve

Additional experiments include:

- Training and validation curves.
- Review-length-based accuracy comparison.
- Hidden-unit sensitivity analysis.
- False Positive and False Negative analysis.
- Computational efficiency comparison.

---

## 🧠 Models Implemented

Five deep learning architectures are implemented and compared.

| Model | Architecture |
|---|---|
| Baseline ANN | Embedding → Flatten → Dense → Output |
| SimpleRNN | Embedding → SimpleRNN(64) → Output |
| LSTM | Embedding → LSTM(64) → Output |
| Stacked LSTM | Embedding → LSTM(64) → LSTM(32) → Output |
| GRU | Embedding → GRU(64) → Output |

All models use a sigmoid output layer for binary classification.

---

## 🔧 Model Configuration

The primary model configurations used in the notebook are:

| Hyperparameter | Value |
|---|---:|
| Vocabulary Size | 10,000 |
| Embedding Dimension | 32 |
| Maximum Sequence Length | 200 |
| Batch Size | 256 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Binary Crossentropy |
| Output Activation | Sigmoid |
| Maximum Epochs | 10 |
| Early Stopping Patience | 2 |
| Random Seed | 42 |
| Prediction Threshold | 0.5 |

Early Stopping monitors validation loss and restores the best model weights.

---

## 📈 Model Performance Comparison

The following results are taken from the actual saved notebook output.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Stacked LSTM** | **87.60%** | 84.91% | 91.56% | **88.11%** | **94.70%** |
| LSTM | 87.19% | 83.74% | **92.43%** | 87.87% | 94.24% |
| GRU | 87.08% | 86.22% | 88.39% | 87.29% | 94.04% |
| Baseline ANN | 85.81% | 86.70% | 84.73% | 85.70% | 93.23% |
| SimpleRNN | 85.32% | **88.11%** | 81.78% | 84.83% | 92.72% |

*Note: These metrics represent the recorded experimental run. Actual results may vary depending on the execution environment and training conditions.*

### Model Efficiency Comparison

| Model | Total Parameters | Recurrent Parameters | Avg. Time / Epoch |
|---|---:|---:|---:|
| Stacked LSTM | 357,281 | 37,248 | 61.94 sec |
| LSTM | 344,897 | 24,832 | 37.26 sec |
| GRU | 338,881 | 18,816 | 35.11 sec |
| Baseline ANN | 729,729 | 0 | 4.73 sec |
| SimpleRNN | 326,273 | 6,208 | 11.67 sec |

### Performance Analysis

- **Stacked LSTM:** Achieves the highest test accuracy, F1-score, and ROC-AUC in the recorded experiment.
- **LSTM:** Achieves the highest recall, making it effective at identifying positive reviews.
- **GRU:** Provides a strong balance between predictive performance, parameter count, and training time.
- **SimpleRNN:** Performs reasonably well but has comparatively lower overall test metrics.
- **ANN:** Provides a fast baseline but requires more total parameters because of the Flatten and Dense layers.

Based on the results, Stacked LSTM provides the best overall classification performance, while GRU offers a competitive alternative with lower computational cost.

---

## 📉 Visualizations and Analysis

The notebook generates several visualizations to understand model behaviour and performance.

| Visualization | Purpose |
|---|---|
| Review Length Distribution | Understand movie-review length patterns. |
| Review Length by Sentiment | Compare review lengths across sentiment classes. |
| Training and Validation Curves | Analyse training performance. |
| Confusion Matrices | Identify classification errors. |
| ROC Curves | Compare classification performance at different thresholds. |
| Gradient Norm Graphs | Study gradient propagation through recurrent layers. |
| Gradient Clipping Comparison | Understand the effect of gradient clipping. |
| Sequence Length Analysis | Evaluate the effect of input sequence length. |
| Hidden Unit Sensitivity | Compare different LSTM and GRU configurations. |
| Accuracy by Review Length | Analyse model performance across review lengths. |

All generated plots are saved in the `plots/` directory.

---

## 🚀 Installation and Execution

### Prerequisites

Make sure the following are installed:

- Python
- Jupyter Notebook
- pip

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### Step 2: Navigate to the Project Folder

```bash
cd RnW_PR5
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Jupyter Notebook

```bash
jupyter notebook DL_PR5.ipynb
```

### Step 6: Execute the Notebook

Run all cells sequentially from top to bottom.

Make sure `IMDB Dataset.csv` is available in the same directory as the notebook before execution.

The notebook generates the `plots/` directory and `model_comparison.csv` during execution.

---

## 🔍 Sentiment Prediction

The notebook includes a custom `predict_sentiment()` function that predicts the sentiment of a new movie review using the best-performing recurrent model selected by F1-score.

**Example:**

```python
review = "The movie was amazing and the performances were excellent."

sentiment, probability = predict_sentiment(review)

print("Predicted Sentiment:", sentiment)
print("Positive Probability:", probability)
```

**Possible Output Format:**

```text
Predicted Sentiment: Positive
Positive Probability: 0.95
```

*The probability shown above is an illustrative example, not a guaranteed output.*

The function performs the same text cleaning, tokenization, and padding operations used during model training.

---

## ⚠️ Limitations

- The embedding layer is trained from scratch without pretrained word embeddings.
- The models use unidirectional recurrent layers.
- The embedding layer does not enable `mask_zero=True`, which can affect the handling of pre-padding tokens.
- Sarcasm, double negation, and mixed opinions can lead to incorrect predictions.
- Longer reviews may lose earlier information because of the maximum sequence length of 200 tokens.
- Training times and evaluation scores depend on the available hardware and execution environment.

---

## 🔮 Future Improvements

Possible extensions of this project include:

- Implementing Bidirectional LSTM and Bidirectional GRU.
- Using pretrained GloVe or Word2Vec embeddings.
- Experimenting with Transformer-based architectures.
- Applying attention mechanisms.
- Improving handling of sarcasm and complex negation.
- Performing systematic hyperparameter tuning.
- Deploying the trained model using Streamlit or Flask.

---

## 🏁 Conclusion

This project demonstrates how deep learning techniques can be applied to Natural Language Processing for movie-review sentiment classification.

By implementing and comparing ANN, SimpleRNN, LSTM, Stacked LSTM, and GRU architectures, the project highlights the importance of recurrent connections and gating mechanisms in processing sequential text.

The recorded experimental results show that **Stacked LSTM achieves the highest overall test accuracy of 87.60%**, while GRU offers a competitive balance between accuracy and computational efficiency.

The practical also provides an understanding of text preprocessing, recurrent architectures, BPTT, gradient problems, model evaluation, and sentiment prediction.

---

## 👨‍💻 Project Information

| Field | Details |
|---|---|
| Project | Deep Learning Practical 5 |
| Domain | Deep Learning |
| Application | Natural Language Processing |
| Task | Binary Sentiment Classification |
| Dataset | IMDB 50K Movie Reviews |
| Language | Python |
| Framework | TensorFlow / Keras |
| Environment | Jupyter Notebook |

**Thank you for visiting this repository!**