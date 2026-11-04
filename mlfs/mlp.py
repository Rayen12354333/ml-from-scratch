"""Fully-connected neural network with backpropagation written by hand (NumPy only)."""
import numpy as np

from .activations import relu, relu_derivative, sigmoid, sigmoid_derivative


class MLP:
    """
    Multi-layer perceptron for binary classification.

    - Hidden layers: ReLU
    - Output layer:  one sigmoid neuron (probability of class 1)
    - Loss:          'mse' (mean squared error) or 'bce' (binary cross-entropy)
    - Training:      plain SGD, one sample per update
    - Init:          He initialisation (good default for ReLU layers)

    Parameters
    ----------
    layer_sizes : e.g. [2, 16, 8, 1] = 2 inputs, hidden layers of 16 and 8, 1 output
    lr          : learning rate
    n_epochs    : number of passes over the data
    loss        : 'mse' or 'bce'
    seed        : random seed for weights and shuffling
    """

    def __init__(self, layer_sizes, lr=0.01, n_epochs=200, loss="mse", seed=42):
        if loss not in ("mse", "bce"):
            raise ValueError("loss must be 'mse' or 'bce'")
        self.layer_sizes = layer_sizes
        self.lr = lr
        self.n_epochs = n_epochs
        self.loss = loss
        self.rng = np.random.default_rng(seed)
        self.weights_, self.biases_ = [], []
        self.cost_history_ = []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            self.weights_.append(self.rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in))
            self.biases_.append(np.zeros(fan_out))

    # ---------- forward ----------
    def forward(self, x):
        """
        Forward pass for one sample.

        Returns
        -------
        activations     : [input, layer 1 output, ..., network output]
        pre_activations : value of each layer *before* its activation function
        """
        activations, pre_activations = [x], []
        last = len(self.weights_) - 1
        for l, (W, b) in enumerate(zip(self.weights_, self.biases_)):
            z = activations[-1] @ W + b
            pre_activations.append(z)
            activations.append(sigmoid(z) if l == last else relu(z))
        return activations, pre_activations

    # ---------- backward ----------
    def backward(self, t, activations, pre_activations):
        """
        Backpropagation for one sample.

        Returns the *descent direction* for each weight and bias
        (minus the gradient of the loss), so the update is  W += lr * step.
        """
        n = len(self.weights_)
        step_w, step_b = [None] * n, [None] * n

        o = activations[-1]
        if self.loss == "mse":
            # MSE + sigmoid: the sigmoid slope o(1-o) stays in the formula,
            # so the signal gets tiny when the output saturates near 0 or 1.
            delta = (t - o) * sigmoid_derivative(o)
        else:
            # BCE + sigmoid: the sigmoid slope cancels out, leaving just the error.
            delta = t - o

        step_w[-1] = np.outer(activations[-2], delta)
        step_b[-1] = delta

        # send the error back through the hidden ReLU layers
        for l in range(n - 2, -1, -1):
            delta = (delta @ self.weights_[l + 1].T) * relu_derivative(pre_activations[l])
            step_w[l] = np.outer(activations[l], delta)
            step_b[l] = delta
        return step_w, step_b

    # ---------- loss ----------
    def compute_loss(self, y_true, y_prob):
        if self.loss == "mse":
            return 0.5 * np.mean((y_true - y_prob) ** 2)
        p = np.clip(y_prob, 1e-15, 1 - 1e-15)
        return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))

    # ---------- training ----------
    def fit(self, X, y):
        self.cost_history_ = []
        for _ in range(self.n_epochs):
            for i in self.rng.permutation(len(X)):
                acts, pre = self.forward(X[i])
                step_w, step_b = self.backward(np.array([y[i]]), acts, pre)
                for l in range(len(self.weights_)):
                    self.weights_[l] += self.lr * step_w[l]
                    self.biases_[l] += self.lr * step_b[l]
            self.cost_history_.append(self.compute_loss(y, self.predict_proba(X)))
        return self

    # ---------- prediction ----------
    def predict_proba(self, X):
        return np.array([self.forward(x)[0][-1][0] for x in X])

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
