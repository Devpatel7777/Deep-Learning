# Deep Learning Practical 6
## Opening the Transformer: Attention, Encoder, Decoder and Inference

**Institute:** Red & White Skill Education  
**Subject:** Deep Learning  
**Notebook:** [`DL_PR6.ipynb`](DL_PR6.ipynb) | **HTML Export:** [`DL_PR6.html`](DL_PR6.html)

## Project Goal

In this practical, I inspect how pretrained Transformer models work without training or fine-tuning any model. Using three Transformer families (encoder-only, decoder-only, and encoder-decoder), I rebuild core attention and normalization equations in NumPy, verify them against real weights, inspect attention heatmaps, evaluate DistilBERT on 200 IMDB reviews, measure practical disadvantages, and build a mini `text_toolkit()` application.

## Pretrained Hugging Face Models Used

| Hugging Face Model ID | Architecture Family | Where Used in Notebook |
|---|---|---|
| `distilbert-base-uncased-finetuned-sst-2-english` | Encoder-only (6 layers, 12 heads) | Tasks 1, 2.6, 3, 4.2–4.8, 6.1–6.3, 6.5 (sentiment, attention inspection, evaluation) |
| `distilbert-base-uncased` | Encoder-only (masked language model) | Task 4.4 (`fill-mask` bidirectional context) |
| `gpt2` | Decoder-only (12 layers, 12 heads) | Tasks 4.7, 5.5–5.7, 6.4 (causal mask, autoregressive loop, decoding strategies, KV-cache, hallucination check) |
| `t5-small` | Encoder-decoder (6 + 6 layers, 8 heads) | Tasks 5.3, 5.4, 6.5 (EN→FR translation, summarisation, cross-attention alignment) |

---

## Core Concepts Explained

### 1. Self-Attention
Self-attention lets every token in a sentence look at every other token in parallel to decide what context matters most. Each token vector is projected into three roles: a **Query** (what clue it is searching for), a **Key** (what topic it advertises), and a **Value** (the information it passes forward). Matching Queries with Keys gives raw scores, which are divided by $\sqrt{d_k}$ so large dot products do not saturate softmax and kill gradients, then turned into weights that blend all Value vectors. In Task 2.6, my hand-computed Layer 0 Head 0 matched DistilBERT's real attention matrix with `0.0` maximum absolute difference.

### 2. Multi-Head Attention
A single attention map can only capture one relationship pattern at a time. Multi-head attention splits DistilBERT's `768` hidden dimensions into `12` smaller `64`-dimensional subspaces, letting each head learn separate `Q`, `K`, and `V` projections before concatenating and mixing them back with an output projection (keeping total compute similar to one full-size head). Plotting six real DistilBERT heads showed different specializations—some heads anchor onto `[CLS]` or `[SEP]`, while others track the previous token or punctuation.

### 3. Positional Encoding
In Task 2.5, shuffling the rows of the input matrix produced the exact same output rows in the shuffled order, proving pure self-attention is order-blind. Positional encoding solves this by adding position information to every token embedding: the original Transformer uses fixed sine and cosine waves across frequencies so relative offsets are easy to learn, whereas DistilBERT learns a lookup table of `512` absolute position vectors (creating its 512-token limit) and T5 uses relative position biases between token pairs.

### 4. Layer Normalization
LayerNorm normalizes features inside **each single token** (`mean = 0`, `std = 1`) and then scales and shifts them using learned `gamma` and `beta` vectors, matching `torch.nn.LayerNorm(8)` in Task 3.7. Unlike BatchNorm—which normalizes each feature column across all items in a batch—LayerNorm does not depend on batch size and stays unaffected by padding tokens in variable-length sentences.

### 5. Masked (Causal) Attention
An encoder like DistilBERT reads bidirectionally (both left and right context), which is great for classification or filling `[MASK]` blanks. However, a decoder predicting the next word cannot peek at future tokens. Placing `-infinity` above the main diagonal *before* softmax forces future weights to `0.0` while keeping valid weights summing to `1.0` (verified in GPT-2 with `0.0` above the diagonal), whereas a padding mask blocks dummy `<PAD>` positions added for batching.

### 6. Cross-Attention
In an encoder-decoder model like `t5-small`, cross-attention connects the two halves: **Queries come from the decoder** (what output word is needed next), while **Keys and Values come from the encoder output** (the encoded source sentence). Just like Luong attention, this lets the decoder look back at relevant source words while generating the target sentence—for example, `_maison` strongly attending to `_house` and `_petite` attending to `_small`.

### 7. Autoregressive Inference and KV-Cache
Decoders generate text autoregressively, predicting **one token at a time** and feeding it back into the input (verified in Task 5.5 where a manual 20-step greedy loop matched `model.generate` identically). Because earlier tokens' Key and Value vectors never change across steps, enabling `use_cache=True` stores them in a **KV-cache** instead of recomputing them repeatedly, cutting 100-token GPT-2 CPU generation time from `29.1443 s` to `5.7290 s` (**`5.09x` speed-up**).

---

## Visual Highlights

![NumPy Scaled Dot-Product Attention](plots/attention_scratch.png)  
*Figure 1 (`plots/attention_scratch.png`): 4×4 attention matrix built from scratch in NumPy (`rows sum = 1.0`).*

![DistilBERT Real Attention Heads](plots/attention_heads.png)  
*Figure 2 (`plots/attention_heads.png`): Six real DistilBERT attention heads across layers showing `[CLS]`/`[SEP]` anchors and previous-token tracking.*

![GPT-2 Causal Attention](plots/gpt2_causal_attention.png)  
*Figure 3 (`plots/gpt2_causal_attention.png`): GPT-2 last-layer causal attention (`max above diagonal = 0.0`).*

![T5-small Cross-Attention Alignment](plots/cross_attention.png)  
*Figure 4 (`plots/cross_attention.png`): `t5-small` cross-attention aligning French output words (`_maison`, `_petite`) to English input words (`_house`, `_small`).*

![Truncation Accuracy Curve](plots/truncation_accuracy.png)  
*Figure 5 (`plots/truncation_accuracy.png`): Zero-shot IMDB accuracy dropping from `0.870` (`512` tokens) to `0.750` (`64` tokens).*

![Latency Scaling](plots/time_vs_length.png)  
*Figure 6 (`plots/time_vs_length.png`): Single CPU forward-pass latency across 32–512 tokens (`64.01 ms` to `387.75 ms`).*

---

## Measured Results (Tasks 5 & 6)

| Measurement | Measured Result |
|---|---|
| IMDB 200-review Zero-Shot Accuracy (`max_length=512`) | `0.8700` (`87.00%`) |
| IMDB Precision / Recall / F1 Score | `0.8889` / `0.8333` / `0.8602` |
| Confusion Matrix (`TN`, `FP`, `FN`, `TP`) | `94`, `10`, `16`, `80` |
| Reviews Exceeding 512 Tokens | `18 / 200` (`9.0%`) |
| Truncation Impact (`max_length=64` vs `512`) | Accuracy `0.750` (`7.20 s`) vs `0.870` (`54.23 s`) |
| CPU Forward-Pass Latency (`32` -> `512` tokens) | `64.01 ms` -> `387.75 ms` |
| GPT-2 KV-Cache Speed-Up (100 new tokens) | **`5.09x` faster** (`29.1443 s` -> `5.7290 s`) |
| GPT-2 Hallucination Check (3 factual prompts) | `3 / 3` graded **Wrong** |

### Two Measured Disadvantages
1. **Fixed Context Window & Sequence-Length Cost:** `18` of `200` IMDB reviews exceeded DistilBERT's `512`-token cap and lost text even at the maximum setting, while truncating to `64` tokens dropped accuracy by `12.0` percentage points (`0.870` → `0.750`). CPU latency also climbed from `64.01 ms` (`32` tokens) to `387.75 ms` (`512` tokens).
2. **Hallucination in Generative Models:** On all three factual prompts (*capital of Australia*, *author of Pride and Prejudice*, *inventor of the telephone*), GPT-2 produced fluent but completely fabricated answers (`3/3` wrong).

---

## Video

> **Video explanation link:** _Add your Google Drive (Anyone with link can view) or YouTube (Unlisted) link here._

---

## Repository Structure

```text
DL_PR6/
├── DL_PR6.ipynb
├── DL_PR6.html
├── README.md
├── requirements.txt
├── .gitignore
└── plots/          # 13 PNG figures generated from notebook execution
```
