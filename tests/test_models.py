"""Checks that the hand-written backprop matches numerical gradients, and that training works."""
import numpy as np
import pytest

from mlfs import MLP, AdalineMomentum, relu, relu_derivative, sigmoid, sigmoid_derivative


def test_activations():
    assert relu(np.array([-2.0, 0.0, 3.0])).tolist() == [0.0, 0.0, 3.0]
    assert relu_derivative(np.array([-1.0, 0.0, 2.0])).tolist() == [0.0, 0.0, 1.0]
    assert sigmoid(0) == pytest.approx(0.5)
    assert sigmoid_derivative(0.5) == pytest.approx(0.25)


@pytest.mark.parametrize("loss", ["mse", "bce"])
def test_backprop_matches_numerical_gradient(loss):
    """Compare backprop with a finite-difference estimate on one sample."""
    rng = np.random.default_rng(0)
    model = MLP([3, 5, 4, 1], loss=loss, seed=1)
    x, t = rng.standard_normal(3), np.array([1.0])

    def sample_loss():
        o = model.forward(x)[0][-1]
        if loss == "mse":
            return 0.5 * np.sum((t - o) ** 2)
        return -np.sum(t * np.log(o) + (1 - t) * np.log(1 - o))

    acts, pre = model.forward(x)
    step_w, _ = model.backward(t, acts, pre)

    eps = 1e-6
    for l, W in enumerate(model.weights_):
        for idx in np.ndindex(W.shape):
            old = W[idx]
            W[idx] = old + eps
            up = sample_loss()
            W[idx] = old - eps
            down = sample_loss()
            W[idx] = old
            numerical = (up - down) / (2 * eps)
            # backward() returns minus the gradient
            assert -step_w[l][idx] == pytest.approx(numerical, abs=1e-6)


def test_adaline_recovers_line():
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 5, (200, 1))
    y = 3.0 * X[:, 0] + 2.0 + rng.normal(0, 0.8, 200)
    model = AdalineMomentum(lr=0.01, momentum=0.9, n_epochs=100, seed=0).fit(X, y)
    assert model.w_[0] == pytest.approx(3.0, abs=0.3)
    assert model.b_ == pytest.approx(2.0, abs=0.5)
    assert model.cost_history_[-1] < model.cost_history_[0]
