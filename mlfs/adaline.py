"""ADALINE (a single linear neuron) trained with mini-batch SGD and momentum."""
import numpy as np


class AdalineMomentum:
    """
    Linear regression neuron: o = w^T x + b, trained on the MSE loss
    E = 1/(2N) * sum((t - o)^2).

    Each epoch shuffles the data and updates the weights after every
    mini-batch. Momentum keeps a running "velocity" so the updates keep
    moving in directions that stay consistent across batches:

        v_t = mu * v_{t-1} + lr * (1/B) * X_batch^T (t - o)
        w   = w + v_t

    Parameters
    ----------
    lr         : learning rate
    momentum   : momentum coefficient mu, in [0, 1)
    n_epochs   : number of full passes over the data
    batch_size : samples per mini-batch
    seed       : random seed for the shuffling (None = not fixed)
    """

    def __init__(self, lr=0.01, momentum=0.9, n_epochs=100, batch_size=32, seed=None):
        self.lr = lr
        self.momentum = momentum
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.seed = seed
        self.w_ = None
        self.b_ = 0.0
        self.cost_history_ = []

    def net_input(self, X):
        return X @ self.w_ + self.b_

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n_samples, n_features = X.shape
        self.w_ = np.zeros(n_features)
        self.b_ = 0.0
        self.cost_history_ = []

        v_w = np.zeros(n_features)  # velocity for the weights
        v_b = 0.0                   # velocity for the bias

        for _ in range(self.n_epochs):
            order = rng.permutation(n_samples)
            X_shuf, y_shuf = X[order], y[order]

            for start in range(0, n_samples, self.batch_size):
                X_b = X_shuf[start:start + self.batch_size]
                y_b = y_shuf[start:start + self.batch_size]
                errors = y_b - self.net_input(X_b)

                v_w = self.momentum * v_w + self.lr * (X_b.T @ errors) / len(y_b)
                v_b = self.momentum * v_b + self.lr * errors.mean()
                self.w_ += v_w
                self.b_ += v_b

            # loss on the full dataset after each epoch
            self.cost_history_.append(0.5 * np.mean((y - self.net_input(X)) ** 2))
        return self

    def predict(self, X):
        return self.net_input(X)
