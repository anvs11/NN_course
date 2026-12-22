"""Этап 4. Полносвязная сеть с одним скрытым слоем."""

from .layers import Dense, ReLU


class MLP:
    def __init__(self, n_inputs, hidden_size, n_classes, rng):
        """Собирает self.hidden (Dense), self.activation (ReLU) и self.output (Dense)."""
        self.hidden = Dense(n_inputs, hidden_size, rng)
        self.activation = ReLU()
        self.output = Dense(hidden_size, n_classes, rng)

    def forward(self, x):
        """Принимает батч (B, n_inputs) и возвращает логиты (B, n_classes)."""
        z1 = self.hidden.forward(x)
        a1 = self.activation.forward(z1)
        logits = self.output.forward(a1)
        return logits

    def backward(self, d_logits):
        """Передаёт градиент через слои в обратном порядке и возвращает d_x."""
        d_a1 = self.output.backward(d_logits)
        d_z1 = self.activation.backward(d_a1)
        d_x = self.hidden.backward(d_z1)
        return d_x

    def step(self, learning_rate):
        """Одним шагом градиентного спуска обновляет веса и смещения обоих слоёв."""
        self.hidden.weights -= learning_rate * self.hidden.d_weights
        self.hidden.bias -= learning_rate * self.hidden.d_bias
        self.output.weights -= learning_rate * self.output.d_weights
        self.output.bias -= learning_rate * self.output.d_bias
