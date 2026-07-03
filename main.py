from __future__ import annotations

from pathlib import Path

import numpy as np

from hopfield import HopfieldNetwork
from patterns import IMAGE_SIZE, add_noise, closest_symbol, load_patterns


MODEL_DIR = Path("model")
WEIGHTS_PATH = MODEL_DIR / "weights.npy"
PATTERNS_PATH = MODEL_DIR / "patterns.npz"
SAMPLE_BANK_PATH = MODEL_DIR / "sample_bank.npz"


def train_model() -> dict[str, np.ndarray]:
    learned_patterns = load_patterns()
    symbols = list(learned_patterns.keys())
    patterns = np.array([learned_patterns[symbol] for symbol in symbols], dtype=np.int8)

    network = HopfieldNetwork(IMAGE_SIZE * IMAGE_SIZE)
    network.train(patterns)

    MODEL_DIR.mkdir(exist_ok=True)
    network.save(str(WEIGHTS_PATH))
    np.savez(PATTERNS_PATH, symbols=np.array(symbols), patterns=patterns)
    save_sample_bank(symbols)

    return learned_patterns


def save_sample_bank(symbols: list[str], limit_per_symbol: int = 500) -> None:
    from patterns import load_sample_bank

    sample_symbols, sample_patterns = load_sample_bank(symbols, limit_per_symbol)

    if len(sample_symbols) > 0:
        np.savez(
            SAMPLE_BANK_PATH,
            symbols=np.array(sample_symbols),
            patterns=sample_patterns,
        )


def load_saved_patterns() -> dict[str, np.ndarray]:
    saved = np.load(PATTERNS_PATH, allow_pickle=False)
    symbols = saved["symbols"].tolist()
    patterns = saved["patterns"]

    return {
        symbol: patterns[index]
        for index, symbol in enumerate(symbols)
    }


def load_saved_sample_bank() -> tuple[np.ndarray, np.ndarray]:
    if not SAMPLE_BANK_PATH.exists():
        return np.array([]), np.array([])

    saved = np.load(SAMPLE_BANK_PATH, allow_pickle=False)

    return saved["symbols"], saved["patterns"]


if __name__ == "__main__":
    learned_patterns = train_model()
    network = HopfieldNetwork(IMAGE_SIZE * IMAGE_SIZE)
    network.load(str(WEIGHTS_PATH))

    symbol = next(iter(learned_patterns))
    noisy_pattern = add_noise(learned_patterns[symbol], 0.05)
    recovered = network.recover(noisy_pattern)
    recovered_symbol = closest_symbol(recovered, learned_patterns)

    print(f"Modelo treinado com {len(learned_patterns)} padrões.")
    print(f"Teste com ruído: esperado={symbol} recuperado={recovered_symbol}")
