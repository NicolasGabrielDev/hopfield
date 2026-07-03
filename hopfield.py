from __future__ import annotations

import numpy as np


class HopfieldNetwork:
    def __init__(self, size: int):
        self.size = size
        self.weights = np.zeros((size, size), dtype=np.float32)

    def train(self, patterns: np.ndarray) -> None:
        if patterns.ndim != 2 or patterns.shape[1] != self.size:
            raise ValueError("Os padrões devem ter formato (quantidade, tamanho).")

        p = patterns.astype(np.float32)
        self.weights = np.linalg.pinv(p) @ p
        np.fill_diagonal(self.weights, 0)
        self.weights = self.weights.astype(np.float32)

    def recover(self, pattern: np.ndarray, max_steps: int = 20) -> np.ndarray:
        state = pattern.astype(np.float32).copy()
        generator = np.random.default_rng(42)

        for _ in range(max_steps):
            previous = state.copy()

            for index in generator.permutation(self.size):
                state[index] = 1.0 if self.weights[index] @ state >= 0 else -1.0

            if np.array_equal(state, previous):
                break

        return state.astype(np.int8)

    def save(self, path: str) -> None:
        np.save(path, self.weights)

    def load(self, path: str) -> None:
        weights = np.load(path)

        if weights.shape != (self.size, self.size):
            raise ValueError("A matriz de pesos não corresponde ao tamanho da rede.")

        self.weights = weights.astype(np.float32)
