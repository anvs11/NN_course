"""Этапы 1–2. От одного нейрона к полносвязному слою."""

import numpy as np


def relu(z):
    """Применяет ReLU поэлементно к скаляру или массиву."""
    z = np.maximum(z, 0)
    return z


class Neuron:
    def __init__(self, weights, bias):
        self.weights = np.asarray(weights)
        self.bias = bias

    def forward(self, x):
        """Вход x формы (D,), выход — скаляр после ReLU."""
        z = np.dot(x, self.weights) + self.bias
        a = relu(z)
        return a


class Dense:
    def __init__(self, n_inputs, n_outputs, rng):
        """Создаёт weights (D, H) и bias (H,); rng — np.random.Generator."""
        self.weights = rng.normal(scale=np.sqrt(2.0 / n_inputs), size=(n_inputs, n_outputs)).astype(np.float32)
        self.bias = np.zeros(n_outputs, dtype=np.float32)

    def forward(self, x):
        """Преобразует (B, D) в (B, H) и запоминает x для backward."""
        self.x = x
        z = x @ self.weights + self.bias
        return z


    def backward(self, d_z):
        """По d_z (B, H) вычисляет self.d_weights, self.d_bias и возвращает d_x (B, D)."""
        self.d_weights = self.x.T @ d_z
        self.d_bias = np.sum(d_z, axis=0)
        d_x = d_z @ self.weights.T
        return d_x



class ReLU:
    def forward(self, z):
        """Применяет relu и сохраняет информацию, нужную backward."""
        self.z = z
        a = relu(z)
        return a

    def backward(self, d_a):
        """Возвращает d_z той же формы, что и d_a. Производная в нуле равна 0."""
        d_z = d_a * (self.z > 0)
        return d_z
