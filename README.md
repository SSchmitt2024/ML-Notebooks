# ML Notebooks

I set up this repo to learn how neural networks work from the ground up, using tools like **NumPy** and **PyTorch**. It has 5 problems, each with some framework code to build on. All the key code sections are my own.

| # | Problem | Goal | Solution |
|---|---------|------|----------|
| 01 | [Coordinate Ascent](01-coordinate-ascent) | Classify Netflix titles as comedy or not from their descriptions | Bag-of-words features + linear model trained with coordinate ascent |
| 02 | [Logistic Regression](02-logistic-regression) | Detect spam emails | Logistic regression with gradient descent and SGD, comparing feature transforms |
| 03 | [CNNs](03-cnns) | Pick out key words in a sentence | 1D CNN built by hand in NumPy, then rebuilt in PyTorch with GloVe embeddings |
| 04 | [PyTorch Transformers](04-Pytorch-Transformers) | Forecast solar power output | MLP vs. PyTorch transformer, tuned with Adam and GPU timing |
| 05 | [Transformers](05-Transformers) | Same forecast, no shortcuts | Transformer from scratch (attention, encoder/decoder, positional encoding), tuned with Optuna |

**Stack:** Python · NumPy · PyTorch · pandas · scikit-learn
