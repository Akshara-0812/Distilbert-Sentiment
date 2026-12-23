# DistilBERT Sentiment Analysis (IMDb)

Fine-tuning **DistilBERT** (`distilbert-base-uncased`) for binary sentiment classification on the IMDb movie review dataset using Hugging Face `transformers`, `datasets`, and `Trainer`.

## Project Overview

This project builds an end-to-end NLP sentiment classifier with clean ML practices:
- **Stratified data splitting** across train, validation, and test sets
- **Fresh model reload** before running full training (after initial sanity/test runs)
- **Best-checkpoint selection** via `load_best_model_at_end=True` (`metric_for_best_model="eval_loss"`)
- **Qualitative stress-testing** on nuanced and sarcastic review examples

## Results

| Metric | Score |
| :--- | :--- |
| **Test Accuracy** | **92.80%** |
| **Test F1 Score** | **92.91%** |

### Validation Loss by Epoch
| Epoch | Validation Loss |
| :--- | :--- |
| **Epoch 1 (Best)** | **0.2212** |
| Epoch 2 | 0.2660 |

> **Note:** Because `load_best_model_at_end=True` with `metric_for_best_model="eval_loss"` was enabled, `Trainer` automatically loaded the **Epoch 1** checkpoint (`0.2212` validation loss) for the final test set evaluation.

## Repository Structure

```text
distilbert-sentiment/
├── distilbert_sentiment.ipynb   # Main Colab notebook with outputs
├── requirements.txt             # Python dependencies
├── .gitignore                   # Excludes large model weights & checkpoints
└── README.md                    # Project documentation
