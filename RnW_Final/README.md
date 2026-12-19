# Deep Learning Practical Exam — Set C (`RnW_Final`)

Five standalone Deep Learning and Computer Vision mini-projects built and executed top-to-bottom inside [`DL_PR_Final_SET_C.ipynb`](DL_PR_Final_SET_C.ipynb).

---

## Steps Covered

1. **Step 1 — ANN (Wine Classification):** Multi-class Softmax ANN (`16 -> 8 -> 3`, `387` params) on `load_wine` (`178` samples, `13` features, `3` classes), saved as [`ann_wine_model.h5`](ann_wine_model.h5).
2. **Step 2 — OpenCV (Vision Pipeline):** BGR→HSV conversion, blue colour mask (`cv2.inRange`), `5x5` erosion/dilation morphology, Sobel edge detection, `5x5` grid visualisation, and Haar-cascade face detection (`minNeighbors=5`, plus `2` vs `8` comparison) across `4` `scikit-image` images and `1` portrait photo ([`images/portrait_face.jpg`](images/portrait_face.jpg)), saved in [`outputs/`](outputs/).
3. **Step 3 — CNN vs ANN Baseline (MNIST):** Digit classification (`20,000` train / `4,000` test MNIST images) comparing a `56,714`-param CNN against a `109,386`-param ANN baseline, showing Top 5 confused pairs, wrong predictions, and `4x4` Conv2D feature maps, saved as [`cnn_mnist_model.h5`](cnn_mnist_model.h5).
4. **Step 4 — RNN / GRU (Temperature Forecasting):** Melbourne daily minimum temperature forecasting (`3,650` days, `look_back=30`) comparing `GRU(32)` against a naive baseline, saved as [`rnn_temperature_model.h5`](rnn_temperature_model.h5).
5. **Step 5 — Transformers (Hugging Face):** Pretrained fill-mask (`distilbert-base-uncased`), extractive QA (`distilbert-base-cased-distilled-squad`, `10` India QA items + Hinglish test), and text generation (`distilgpt2`, `temperature=0.5` vs `1.5`).
6. **Step 6 — Comparison, Reflection & Deliverables:** Final results summary table, written reflection, `requirements.txt`, and [`summary_report.md`](summary_report.md).

---

## Datasets Used

| Step | Dataset | Link / Source |
|---|---|---|
| Step 1 | Wine Recognition (`178` rows, `13` features, `3` classes) | `sklearn.datasets.load_wine` / [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine) |
| Step 2 | `4` `scikit-image` samples (`astronaut`, `coffee`, `chelsea`, `rocket`) + `1` portrait | `skimage.data` + [`images/portrait_face.jpg`](images/portrait_face.jpg) |
| Step 3 | MNIST Handwritten Digits (`20,000` train / `4,000` test) | `tensorflow.keras.datasets.mnist` |
| Step 4 | Daily Minimum Temperatures in Melbourne (`3,650` days, `1981–1990`) | [Melbourne Temps CSV](https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv) |
| Step 5 | `5` India paragraphs (ISRO, Taj Mahal, Indian Railways, UPI, Mumbai) | Pretrained Hugging Face pipelines |

---

## Results Summary

| Step / Topic | Task Type | Key Metric | Measured Result |
|---|---|---|---|
| **1. ANN (Wine)** | Multi-class Classification | Test Accuracy | **`97.22%`** (`Test Loss: 0.0581`, `35/36`) |
| **2. OpenCV (Vision)** | Preprocessing & Detection | Faces Detected (`minNeighbors=5`) | **`2` faces** (`Astronaut: 1`, `Portrait: 1`; `minN=2 -> 2` vs `8 -> 1`) |
| **3. CNN vs ANN (MNIST)** | Image Classification | Test Accuracy | **CNN `97.60%`** (`56,714` params) vs **ANN `95.30%`** (`109,386` params) |
| **4. RNN / GRU (Temps)** | Time-series Regression | RMSE / MAE (°C) | **GRU `2.216 °C` / `1.742 °C`** vs **Naive `2.481 °C` / `1.953 °C`** |
| **5. Transformers (NLP)** | Fill-Mask, QA & Generation | QA Accuracy (manual check) | **`9 / 10` correct** (Unanswerable `0.1455`, Hinglish `0.1998`) |

---

## Visual Output

![OpenCV 5x5 Grid](outputs/opencv_5x5_grid.png)  
*Step 2: 5×5 OpenCV preprocessing grid across Astronaut, Coffee, Chelsea Cat, Rocket, and Portrait.*

---

## How to Install and Run

```bash
pip install -r requirements.txt
jupyter notebook DL_PR_Final_SET_C.ipynb
```

Run all cells top-to-bottom (`84` code cells). First run downloads MNIST, Melbourne CSV, and the three Hugging Face pipelines (~700 MB).

---

## Video

> **Video explanation link:** _Paste your 5–10 min face + screen Google Drive or Unlisted YouTube link here._

---

## Repository Structure

```text
RnW_Final/
├── DL_PR_Final_SET_C.ipynb
├── ann_wine_model.h5
├── cnn_mnist_model.h5
├── rnn_temperature_model.h5
├── summary_report.md
├── requirements.txt
├── README.md
├── .gitignore
├── images/
│   └── portrait_face.jpg
└── outputs/        # 31 saved OpenCV JPGs (including Portrait + HSV) and 5x5 grid PNG
```
