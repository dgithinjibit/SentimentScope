# SentimentScope

Binary sentiment classification of IMDB movie reviews with a Transformer built from scratch in PyTorch — no pretrained weights, no fine-tuning libraries. Final project of Udacity's Programming Transformers with PyTorch (AWS AI & ML Scholars Program).

## Results

| Metric | Value |
|---|---|
| Test accuracy (25,000 held-out reviews) | **80.75%** (rubric requirement: >75%) |
| Test loss | 0.5194 |
| Macro F1 | 0.80 |
| Epochs / batch size / max sequence length | 5 / 32 / 256 |

Per-class performance:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.91 | 0.68 | 0.78 |
| Positive | 0.74 | 0.94 | 0.83 |

The model leans positive: it catches 94% of positive reviews but only 68% of negative ones — high precision when it says "negative", high recall when it hunts for "positive".

## Approach

- **Data** — IMDB via `load_dataset("stanfordnlp/imdb")`; stratified train/validation split; 25,000-review test set held out for final evaluation.
- **Tokenization** — `bert-base-uncased` subword tokenizer with padding and truncation to 256 tokens, inside a custom PyTorch `IMDBDataset`.
- **Model (`DemoGPT`)** — custom Transformer encoder adapted for binary classification: multi-head self-attention blocks, mean pooling over non-padded token representations, two-logit classification head. Padding masks exclude [PAD] tokens from attention and pooling.
- **Training** — manual training loop with gradient clipping and a learning-rate schedule; validation each epoch; model checkpoint saved.
- **Inference** — loads `sentimentscope_demogpt.pth` and predicts label + confidence for raw review text:

```text
[Positive | 0.982] This movie was absolutely fantastic, I loved every minute of it!
[Negative | 0.997] Terrible plot, awful acting, and a complete waste of time.
[Negative | 0.655] It was okay, not great but not terrible either.
```

## Repo contents

```text
sentimentscope-sentiment-analysis-using-transform.ipynb                # full pipeline: data -> EDA -> model -> training -> evaluation -> report
sentimentscope_demogpt.pth    # trained model checkpoint
README.md
```

The IMDB dataset is not included (per submission rules); the notebook downloads it automatically.

## Run it

1. Open the notebook on Kaggle with GPU enabled (Settings -> Accelerator).
2. Run all cells top to bottom. Do not `pip install torch` — Kaggle's preinstalled build is already CUDA-enabled; reinstalling it breaks GPU access.
3. Optional: add an `HF_TOKEN` secret (Add-ons -> Secrets) for higher Hugging Face Hub rate limits.

## Key takeaways

1. Subword tokenization with BERT's WordPiece vocabulary handles rare words and morphology efficiently, unlike character-level tokenization.
2. Mean-pooling over non-padded token representations gives a compact sequence-level embedding suitable for binary classification.
3. A from-scratch Transformer encoder can exceed 75% test accuracy on IMDB with proper padding masks, gradient clipping, and a modest learning-rate schedule.
4. Padding masks are critical — without them, attention over [PAD] tokens dilutes the pooled representation and hurts accuracy.

## Acknowledgments

Dataset: Maas et al., 2011, Learning Word Vectors for Sentiment Analysis (https://ai.stanford.edu/~amaas/data/sentiment/). Built for the Udacity x AWS AI & ML Scholars Program.
