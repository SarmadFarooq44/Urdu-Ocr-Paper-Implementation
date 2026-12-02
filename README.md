# Unified Urdu OCR (Printed + Handwritten)

This is a reference implementation of an Urdu text-line OCR model. One model reads both **printed** (Nastaliq) and **handwritten** Urdu. A CNN + Transformer encoder is trained with **CTC loss**, and a Transformer decoder trained with **cross-entropy** is initialised from a pretrained Urdu language model.

The whole pipeline lives in a single, commented Jupyter notebook, so it is easy to read, change and extend.

---

## Architecture

```
Line image (1600 × 64, grayscale)
        │
        ▼
  CNN feature extractor ──► sequence (W/4 × 256)
        │
        ▼
  Linear projection + learnable positional embeddings
        │
        ▼
  Transformer Encoder ──► CTC head ──► CTC loss
        │ (memory)
        ▼
  Transformer Decoder (initialised from HF Urdu LM) ──► Cross-Entropy loss

  Total loss = α · CTC + (1 − α) · XE      (α = 0.5 by default)
```

**Key features**
- **Joint CTC + attention training.** CTC aligns the encoder output to the text; the decoder adds language modelling.
- **Pretrained decoder.** The token embeddings, positional embeddings, self-attention, FFN and layer norms are loaded from [`abdulrehmanraja/urdu-news-1m-model`](https://huggingface.co/abdulrehmanraja/urdu-news-1m-model). Cross-attention starts from random weights.
- **Shared vocabulary.** The CTC head and the decoder both use the Hugging Face tokenizer, extended with `<pad>`, `<sos>`, `<eos>` and `<blank>`.
- **TACo-style augmentation.** The image is cut into a grid of tiles, and a random subset of tiles gets Gaussian noise or is swapped with another tile.
- **Three training modes:** `printed`, `hand`, or `unified`. The unified mode merges the printed and handwritten CSVs automatically.
- **Evaluation** by Character Error Rate (CER), plus helpers to load a checkpoint and predict a single image.

---

## Datasets

The notebook expects CSV files with **no header** and two columns, `image_path,label`:

```
./images/0001.png,یہ ایک مثال ہے
```

| Type        | Dataset            | Used for     |
|-------------|--------------------|--------------|
| Printed     | UPTI 2.0           | Train / Val  |
| Printed     | URTI               | Test         |
| Handwritten | NUST-UHWR          | Train / Val / Test |

The datasets are **not included** in this repository. Download them from their original sources and set the paths in the `CFG` dictionary.

---

## Getting Started

### 1. Install the requirements
Requires Python 3.10+.

```bash
pip install torch torchvision transformers pillow numpy tqdm
```

A CUDA GPU is strongly recommended. The default settings were run with batch size 8.

### 2. Set the paths
Open `urdu_unified_ocr.ipynb` and edit `CFG` in the setup cell:

```python
CFG = {
    "train_csv_printed": "./UPTI-2/.../train/labels.csv",
    "train_csv_hand":    "./UHWR/.../train.csv",
    ...
}
```

### 3. Train
```python
state = fit(split="unified")   # or "printed" / "hand"
```
The checkpoint with the best validation CER is saved to `./checkpoints/unified_best_<split>.pt`.

### 4. Evaluate and predict
```python
evaluate_csv("./checkpoints/unified_best_unified.pt", CFG["test_csv_hand"], desc="Handwritten Test")
predict_line("./checkpoints/unified_best_unified.pt", "./some_line.png")
```

---

## Default Hyperparameters

| Parameter        | Value        |
|------------------|--------------|
| Input size       | 1600 × 64    |
| Optimizer        | AdamW        |
| Learning rate    | 3e-3         |
| Weight decay     | 1e-2         |
| Dropout          | 0.1          |
| CTC weight (α)   | 0.5          |
| Batch size       | 8            |
| TACo grid        | 4 × 8        |
| Decoding         | Greedy       |

---

## Roadmap
- [ ] Beam search decoding
- [ ] Mixed-precision training (`torch.cuda.amp`)
- [ ] CTC-only vs. decoder-only comparison
- [ ] Report CER/WER results on the UPTI 2.0, URTI and NUST-UHWR test sets

---

## Acknowledgements
- The design follows a unified printed and handwritten Urdu OCR paper: CNN + Transformer encoder with CTC, a vanilla Transformer decoder, and TACo augmentation. <!-- add the paper citation here -->
- The pretrained Urdu LM is [abdulrehmanraja/urdu-news-1m-model](https://huggingface.co/abdulrehmanraja/urdu-news-1m-model).
- The datasets are UPTI 2.0, URTI and NUST-UHWR.

## Author
**Sarmad**. Feel free to open an issue or a pull request.
