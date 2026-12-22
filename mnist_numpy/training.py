"""Этап 4. Обучение на мини-батчах."""

import numpy as np

from .loss import softmax_cross_entropy


def train_epoch(model, x, labels, batch_size, learning_rate, rng):
    """Перемешивает объекты и проводит один проход по обучающей выборке.

    Для каждого мини-батча считает логиты, потери и градиенты, затем
    обновляет модель. Возвращает среднюю потерю по всем объектам эпохи,
    вычисленную по потерям мини-батчей перед соответствующими обновлениями.
    """
    n_samples = x.shape[0]
    indices = rng.permutation(n_samples)
    total_loss = 0.0

    for start_idx in range(0, n_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_samples)
        batch_indices = indices[start_idx:end_idx]
        x_batch = x[batch_indices]
        labels_batch = labels[batch_indices]

        logits = model.forward(x_batch)
        loss, d_logits = softmax_cross_entropy(logits, labels_batch)
        total_loss += loss * (end_idx - start_idx)

        model.backward(d_logits)
        model.step(learning_rate)
    return total_loss / n_samples
