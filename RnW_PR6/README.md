# Deep Learning Practical 6 — Understanding Transformers

> **Topic:** Attention, Encoder, Decoder and Inference  
> **Primary Notebook:** `DL_PR6.ipynb`

## 1. Project Overview

This project is a hands-on exploration of the Transformer architecture. It explains how attention works, how Transformer encoder and decoder blocks are structured, and how pretrained models can be used for text understanding and generation.

The practical combines small NumPy implementations of core equations with experiments on pretrained Hugging Face models. It also evaluates sentiment classification on a sample of IMDB reviews and builds a simple text-processing application.

**Important:** This notebook uses pretrained models for inference and inspection. It does **not** train or fine-tune a model.

## 2. Project Objectives

- Understand tokenisation, Query-Key-Value (Q-K-V), and scaled dot-product attention.
- Implement attention-related calculations and Layer Normalization using NumPy.
- Inspect multi-head attention, positional encodings, and real model attention maps.
- Understand the difference between bidirectional, causal, padding, and cross-attention.
- Compare encoder-only, decoder-only, and encoder-decoder Transformer families.
- Explore autoregressive generation and the effect of the Key-Value (KV) cache.
- Evaluate a pretrained sentiment model and examine practical limitations such as truncation and hallucination.
- Build a reusable `text_toolkit(text)` function for sentiment analysis, summarisation, and English-to-French translation.

## 3. Models Used

| Model | Transformer Family | Purpose |
|---|---|---|
| `distilbert-base-uncased-finetuned-sst-2-english` | Encoder-only | Sentiment analysis, tokenisation, encoder inspection, and attention analysis |
| `distilbert-base-uncased` | Encoder-only | Fill-mask demonstration |
| `gpt2` | Decoder-only | Causal attention, autoregressive text generation, decoding strategies, and hallucination check |
| `t5-small` | Encoder-decoder | English-to-French translation, summarisation, and cross-attention inspection |

All models are loaded from Hugging Face Transformers. The first run may download model files and tokenizer data.

## 4. Dataset and Text Inputs

- **IMDB Dataset:** A deterministic sample of 200 reviews is selected from the public IMDB `test` split using seed `42`.
- **Labels:** `0` represents Negative and `1` represents Positive.
- **Additional Text Inputs:** The notebook also tests a movie-review passage, a NASA James Webb Space Telescope news passage, and a personal reflection passage.
- **No IMDB Training:** The DistilBERT sentiment model was fine-tuned on SST-2, not on the IMDB sample. The IMDB experiment is a zero-shot evaluation of that existing model.

## 5. Practical Workflow

The notebook is organised into six main tasks.

### Task 1 — Introduction, History, Pipelines and Tokenizer

- Run a pretrained DistilBERT sentiment-analysis pipeline.
- Review the development of attention and Transformers.
- Inspect tokens, token IDs, special tokens, padding, and attention masks.
- Examine the model structure and parameter count.

### Task 2 — Self-Attention and Scaled Dot-Product Attention

- Build a small scaled dot-product attention example with NumPy.
- Study why the attention scores are divided by `sqrt(d_k)`.
- Compare Transformer self-attention with Luong dot attention.
- Demonstrate why self-attention alone does not encode word order.
- Compare the NumPy calculation with attention weights from a real DistilBERT layer.

**Attention Formula:**

`Attention(Q, K, V) = softmax((Q × Kᵀ) / √dₖ) × V`

### Task 3 — Multi-Head Attention, Positional Encoding and Layer Normalization

- Inspect selected attention heads from DistilBERT.
- Measure attention-head diversity using entropy.
- Implement sinusoidal positional encoding.
- Inspect learned positional embeddings in DistilBERT.
- Implement Layer Normalization and compare it with Batch Normalization.

### Task 4 — Transformer Encoder Architecture and Masked Self-Attention

- Inspect the DistilBERT encoder blocks and parameter distribution.
- Demonstrate masked-word prediction using a fill-mask pipeline.
- Visualise bidirectional attention in DistilBERT.
- Build a causal mask and verify it using GPT-2.
- Compare padding masks with causal masks.

### Task 5 — Cross-Attention, Decoder Architecture and Inference

- Explore T5 translation and summarisation.
- Visualise decoder-to-encoder cross-attention.
- Implement a manual greedy autoregressive generation loop with GPT-2.
- Compare greedy decoding, beam search, temperature sampling, top-k, and top-p.
- Measure generation speed with and without the KV cache.

### Task 6 — Mini Application, Evaluation and Practical Limitations

- Evaluate DistilBERT on 200 IMDB reviews.
- Measure how input truncation affects accuracy and runtime.
- Measure CPU inference time at different sequence lengths.
- Test GPT-2 on three simple factual prompts to demonstrate hallucination risk.
- Build and test `text_toolkit(text)`.
- Record observations and final reflections.

## 6. Mini Application — Text Toolkit

The notebook combines DistilBERT and T5-small in one helper function:

`text_toolkit(text)`

For a given text input, it returns:

| Output | Description |
|---|---|
| Status | Reports whether the input is valid and whether a long input was truncated |
| Sentiment | POSITIVE or NEGATIVE prediction by DistilBERT |
| Score | Confidence score for the sentiment prediction |
| Summary | Short summary generated by T5-small |
| French Translation | French translation of the generated summary |

The function also handles empty input and truncates long input to the model's 512-token limit for the sentiment step.

## 7. Key Results

The following are the results recorded during notebook execution.

| Experiment | Result |
|---|---|
| Initial sentiment examples | All 5 sample sentences received the expected labels; confidence scores were at least 0.9985 |
| DistilBERT on 200 IMDB test reviews | Accuracy: 87.00% |
| Precision | 0.8889 |
| Recall | 0.8333 |
| F1-score | 0.8602 |
| IMDB truncation experiment | Accuracy decreased from 0.870 to 0.750 when maximum length was reduced from 512 to 64 tokens |
| Reviews longer than 512 tokens | 18 out of 200 reviews (9%) |
| CPU sequence-length timing | 64.01 ms at 32 tokens and 387.75 ms at 512 tokens |
| GPT-2 factual-prompt test | All 3 tested factual prompts were graded as incorrect |
| KV-cache experiment | Generation time reduced from 29.1443 seconds to 5.7290 seconds for 100 new tokens (about 5.09× faster) |
| Attention verification | NumPy attention calculation matched the selected DistilBERT attention head with a maximum absolute difference of 0.0 |

*Note: Runtime and some model outputs can vary depending on hardware, software versions, and model download revisions.*

## 8. Technologies and Libraries

The following technologies and Python libraries are used:

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- NumPy
- Pandas
- Matplotlib
- Seaborn
- SentencePiece
- Jupyter Notebook

## 9. Installation and Setup

### Step 1: Clone or Download the Project

Keep `DL_PR6.ipynb` in your project directory.

### Step 2: Create a Virtual Environment (Recommended)

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Mac/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Required Libraries

```bash
python -m pip install --upgrade pip

pip install torch transformers datasets numpy pandas matplotlib seaborn sentencepiece jupyter
```

For specific CPU or GPU versions of PyTorch, visit:

https://pytorch.org/get-started/locally/

### Step 4: Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `DL_PR6.ipynb` in your Jupyter Notebook interface.

## 10. How to Run the Project

1. Start Jupyter Notebook.
2. Open `DL_PR6.ipynb`.
3. Run all cells from top to bottom.
4. Allow the pretrained models and datasets to download.
5. Check the generated plots and `requirements.txt` file after execution.

The notebook automatically selects CUDA when available; otherwise, it runs on the CPU.

## 11. Generated Visualisations

The notebook saves the following PNG charts in the `plots/` directory:

1. `attention_scratch.png`
2. `attention_heads.png`
3. `attention_entropy.png`
4. `positional_encoding.png`
5. `learned_positions.png`
6. `parameter_distribution.png`
7. `bidirectional_attention.png`
8. `causal_mask.png`
9. `gpt2_causal_attention.png`
10. `cross_attention.png`
11. `confusion_matrix.png`
12. `truncation_accuracy.png`
13. `time_vs_length.png`

It also creates a `requirements.txt` file containing package versions detected in the active Python environment.

## 12. Package Versions

The notebook recorded the following versions during execution:

| Package | Version |
|---|---|
| Transformers | 4.52.3 |
| PyTorch | 2.14.1 |
| Datasets | 3.6.0 |
| NumPy | 2.2.6 |
| Pandas | 2.3.3 |
| Matplotlib | 3.8.4 |
| Seaborn | 0.13.2 |
| SentencePiece | 0.2.0 |

For reproducibility, use the generated `requirements.txt` from the same environment.

## 13. Limitations

- This is an educational practical focused on understanding and inference; it does not train or fine-tune the listed models.
- DistilBERT's sentiment classifier is specialised for SST-2-style sentiment data. It can misinterpret other text.
- DistilBERT has a 512-token input limit in the experiments shown. Longer inputs are truncated.
- Transformer attention has a sequence-length cost that grows approximately quadratically with the number of tokens.
- GPT-2 can generate fluent but incorrect information. Its output should not be treated as verified fact.
- Results may differ across CPU/GPU hardware and library versions.

## 14. Project Folder Structure

After running the notebook, the project directory can look like this:

```text
DL-PR6/
│
├── DL_PR6.ipynb
├── README.md
├── requirements.txt
│
└── plots/
    ├── attention_scratch.png
    ├── attention_heads.png
    ├── attention_entropy.png
    ├── positional_encoding.png
    ├── learned_positions.png
    ├── parameter_distribution.png
    ├── bidirectional_attention.png
    ├── causal_mask.png
    ├── gpt2_causal_attention.png
    ├── cross_attention.png
    ├── confusion_matrix.png
    ├── truncation_accuracy.png
    └── time_vs_length.png
```

## 15. Conclusion

This practical provides a hands-on understanding of the Transformer architecture and its major components. It covers self-attention, multi-head attention, positional encoding, encoder and decoder architectures, cross-attention, and autoregressive text generation.

By experimenting with DistilBERT, GPT-2, and T5-small, the project demonstrates how different Transformer models work in real-world Natural Language Processing (NLP) tasks.

The practical also highlights important challenges such as input truncation, inference time, and hallucination, providing a foundation for further learning in Deep Learning and NLP.

---

**Project:** Deep Learning Practical 6  
**Notebook:** `DL_PR6.ipynb`  
**Domain:** Deep Learning | Natural Language Processing | Transformers
