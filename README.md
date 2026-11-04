# ml-from-scratch

Small neural network models written with **NumPy only**: no PyTorch, no TensorFlow, no scikit-learn models.
The forward pass, backpropagation and training loops are written by hand, and the backprop is checked against numerical gradients.

| Model | What it shows | Result |
|---|---|---|
| **ADALINE** + mini-batch SGD + momentum | Training loop, batching, momentum | Recovers `y = 3x + 2` as `y = 3.14x + 1.75` from noisy data |
| **MLP** (ReLU hidden layers, sigmoid output) | Backpropagation, He initialisation, any number of layers | **94% test accuracy** on the two-moons dataset |
| **MSE vs binary cross-entropy** | Why BCE is the standard loss for classification | BCE reaches 95% train accuracy in **6 epochs** vs **27** for MSE |

## 1. ADALINE with mini-batch SGD and momentum

A single linear neuron. It updates after every batch of 32 samples instead of after the whole dataset.
Momentum keeps a running "velocity", so steps that keep pointing the same way speed up and zig-zags are smoothed out.

![ADALINE fit and loss curve](figures/adaline.png)

## 2. MLP with hand-written backpropagation

Network `2 → 16 → 8 → 1`, ReLU in the hidden layers and a sigmoid at the output, trained with SGD (one sample per update).
Two interleaving half-moons can't be split by a straight line, so the network has to learn a curved boundary.
Circles are training points; triangles are held-out test points (30%).

![Decision boundaries](figures/decision_boundaries.png)

## 3. MSE vs binary cross-entropy

With a sigmoid output, the error signal under MSE is `(t − o) · o(1 − o)`. When the model is confidently wrong
(`o ≈ 0.01`, `t = 1`), the `o(1 − o)` factor is about 0.01, so learning nearly stops just when it matters most.
Under BCE that factor cancels and the signal is simply `t − o`.

Same network, same seed, same learning rate; only the loss changes:

![MSE vs BCE](figures/mse_vs_bce.png)

The two losses are on different scales, so the left plot (accuracy per epoch) is the fair comparison.
BCE gets to 95% training accuracy in 6 epochs; MSE needs 27.
Both models end up fitting the training set a bit too closely (~99% train vs 92–94% test), which is expected with only 210 training points.

## Project structure

```
mlfs/
  activations.py   ReLU, sigmoid and their derivatives
  adaline.py       AdalineMomentum: mini-batch SGD + momentum
  mlp.py           MLP: forward, backward, MSE / BCE loss, SGD training
notebooks/
  demo.ipynb       Runs all three experiments and makes the figures
tests/
  test_models.py   Backprop vs numerical gradients (MSE and BCE), ADALINE sanity check
figures/           Plots used in this README
```

## Run it

```bash
pip install -r requirements.txt
pytest                       # 4 tests, including the gradient check
jupyter notebook notebooks/demo.ipynb
```

```python
from mlfs import MLP
model = MLP([2, 16, 8, 1], lr=0.05, n_epochs=300, loss="bce").fit(X_train, y_train)
model.predict(X_test)
```
