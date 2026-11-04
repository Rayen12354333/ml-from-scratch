"""Activation functions and their derivatives (NumPy only)."""
import numpy as np


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    """Derivative of ReLU with respect to its input z (1 where z > 0, else 0)."""
    return (z > 0).astype(float)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivative(a):
    """Derivative of the sigmoid, written in terms of its output a = sigmoid(z)."""
    return a * (1.0 - a)
