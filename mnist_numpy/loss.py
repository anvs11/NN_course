"""Этап 3. Кросс-энтропия для многоклассовой классификации."""

import numpy as np


def softmax_cross_entropy(logits, labels):
    """Принимает логиты (B, C) и целые метки (B,) в диапазоне [0, C).

    Возвращает (loss, d_logits). loss — среднее по батчу, d_logits —
    градиент этого среднего по каждому элементу logits, форма (B, C).
    Вычисления должны оставаться устойчивыми для больших логитов.
    """
    B, C = logits.shape
    logits_stable = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits_stable)
    sum_exp = np.sum(exp_logits, axis=1, keepdims=True)
    probabilities = exp_logits / sum_exp
    log_sum_exp = np.log(sum_exp)
    log_softmax_correct = logits_stable[np.arange(B), labels] - log_sum_exp.flatten()
    loss = -np.mean(log_softmax_correct)
    one_hot_labels = np.zeros_like(logits)
    one_hot_labels[np.arange(B), labels] = 1.0
    d_logits = (probabilities - one_hot_labels) / B
    return loss, d_logits
