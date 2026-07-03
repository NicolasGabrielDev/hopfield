from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


IMAGE_SIZE = 28
SYMBOLS = ["0", "3", "5", "7", "9"]
SEPARATION_WEIGHT = 0.35
DATASET_FILES = [
    "CompleteDataSet_testing_tuples.npy",
    "CompleteDataSet_training_tuples.npy",
    "CompleteDataSet_validation_tuples.npy",
    "CompleteDataSet_tuples.npy",
]


def image_to_pattern(image: Image.Image, size: int = IMAGE_SIZE) -> np.ndarray:
    grayscale = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    values = np.asarray(grayscale, dtype=np.uint8)

    if values.mean() > 127:
        values = 255 - values

    threshold = 127

    return np.where(values.reshape(-1) > threshold, 1, -1).astype(np.int8)


def pattern_to_matrix(pattern: np.ndarray, size: int = IMAGE_SIZE) -> list[list[int]]:
    return pattern.reshape((size, size)).astype(int).tolist()


def add_noise(pattern: np.ndarray, noise_ratio: float, seed: int | None = None) -> np.ndarray:
    noisy = pattern.copy()
    amount = int(noisy.size * noise_ratio)

    if amount == 0:
        return noisy

    generator = np.random.default_rng(seed)
    indexes = generator.choice(noisy.size, amount, replace=False)
    noisy[indexes] *= -1

    return noisy


def closest_symbol(pattern: np.ndarray, learned_patterns: dict[str, np.ndarray]) -> str:
    return min(
        learned_patterns,
        key=lambda symbol: int(np.sum(pattern != learned_patterns[symbol])),
    )


def closest_pattern(pattern: np.ndarray, learned_patterns: dict[str, np.ndarray]) -> tuple[str, np.ndarray]:
    symbol = closest_symbol(pattern, learned_patterns)

    return symbol, learned_patterns[symbol]


def load_patterns() -> dict[str, np.ndarray]:
    dataset = _load_dataset()
    patterns: dict[str, np.ndarray] = {}

    for symbol in SYMBOLS:
        samples = [
            tuple_image_to_pattern(image)
            for image, label in dataset
            if str(label) == symbol
        ]

        if samples:
            patterns[symbol] = _best_sample(symbol, samples, patterns)

    if len(patterns) != len(SYMBOLS):
        raise RuntimeError("O dataset local não contém todos os dígitos de 0 a 9.")

    return patterns


def load_sample_bank(symbols: list[str], limit_per_symbol: int = 500) -> tuple[np.ndarray, np.ndarray]:
    dataset = _load_dataset()
    counts = {symbol: 0 for symbol in symbols}
    sample_symbols: list[str] = []
    sample_patterns: list[np.ndarray] = []

    for image, label in dataset:
        symbol = str(label)

        if symbol not in counts or counts[symbol] >= limit_per_symbol:
            continue

        sample_symbols.append(symbol)
        sample_patterns.append(tuple_image_to_pattern(image))
        counts[symbol] += 1

        if all(count >= limit_per_symbol for count in counts.values()):
            break

    return np.array(sample_symbols), np.array(sample_patterns, dtype=np.int8)


def tuple_image_to_pattern(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image)

    if values.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("As imagens do dataset devem ter tamanho 28x28.")

    return np.where(values.reshape(-1) > 0, 1, -1).astype(np.int8)


def _best_sample(
    symbol: str,
    samples: list[np.ndarray],
    already_selected: dict[str, np.ndarray],
) -> np.ndarray:
    if already_selected:
        return max(
            samples,
            key=lambda sample: _sample_score(symbol, sample, already_selected),
        )

    target = image_to_pattern(_draw_digit(symbol))

    return max(samples, key=lambda sample: _dice_score(sample, target))


def _sample_score(
    symbol: str,
    sample: np.ndarray,
    already_selected: dict[str, np.ndarray],
) -> float:
    target = image_to_pattern(_draw_digit(symbol))
    min_distance = min(
        int(np.sum(sample != selected_pattern))
        for selected_pattern in already_selected.values()
    )

    return _dice_score(sample, target) + SEPARATION_WEIGHT * (min_distance / sample.size)


def _dice_score(first: np.ndarray, second: np.ndarray) -> float:
    first_pixels = first == 1
    second_pixels = second == 1
    intersection = int(np.logical_and(first_pixels, second_pixels).sum())
    total = int(first_pixels.sum() + second_pixels.sum())

    return (2 * intersection) / max(total, 1)


def _draw_digit(symbol: str) -> Image.Image:
    image = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 255)
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    except OSError:
        font = ImageFont.load_default()

    box = draw.textbbox((0, 0), symbol, font=font)
    x = (IMAGE_SIZE - (box[2] - box[0])) // 2 - box[0]
    y = (IMAGE_SIZE - (box[3] - box[1])) // 2 - box[1]
    draw.text((x, y), symbol, fill=0, font=font)

    return image


def _load_dataset() -> np.ndarray:
    for file_name in DATASET_FILES:
        path = Path(file_name)

        if path.exists():
            return np.load(path, allow_pickle=True)

    raise FileNotFoundError("Coloque CompleteDataSet_testing_tuples.npy no diretório do projeto.")
