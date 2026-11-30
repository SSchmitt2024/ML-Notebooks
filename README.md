# ML Notebooks

I set up this repo to learn how neural networks work from the ground up, using tools like **NumPy** and **PyTorch**. It has 5 problems, each with some framework code to build on. All the key code sections are my own.

| # | Problem | Goal | Solution | Result |
|---|---------|------|----------|--------|
| 01 | [Coordinate Ascent](01-coordinate-ascent) | Classify Netflix titles as comedy or not from their descriptions | Bag-of-words features + linear model trained with coordinate ascent | 75% test accuracy |
| 02 | [Logistic Regression](02-logistic-regression) | Detect spam emails | Logistic regression with gradient descent and SGD, comparing feature transforms | 6% test error (log features) |
| 03 | [CNNs](03-cnns) | Pick out key words in a sentence | 1D CNN built by hand in NumPy, then rebuilt in PyTorch with GloVe embeddings | MSE 0.17 → 0.018 |
| 04 | [PyTorch Transformers](04-Pytorch-Transformers) | Forecast solar power output | MLP vs. PyTorch transformer, tuned with Adam and GPU timing | Train loss 1.01 → 0.43 |
| 05 ⭐ | [Transformers](05-Transformers) | Same power forecast | Transformer from scratch (attention, encoder/decoder, positional encoding), tuned with Optuna | Test MSE 0.45 |

**Stack:** Python · NumPy · PyTorch · pandas · scikit-learn

Requires **Python 3.13** (gensim doesn't support 3.14 yet).

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
