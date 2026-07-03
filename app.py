from __future__ import annotations

import hashlib
from io import BytesIO

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

from hopfield import HopfieldNetwork
from main import (
    PATTERNS_PATH,
    WEIGHTS_PATH,
    load_saved_patterns,
    load_saved_sample_bank,
    train_model,
)
from patterns import IMAGE_SIZE, add_noise, closest_pattern, closest_symbol, image_to_pattern, pattern_to_matrix


app = Flask(__name__, static_folder="static")

TECHNICAL_CARDS = [
    {
        "title": "Padrões Escolhidos: 0, 3, 5, 7 e 9",
        "text": "Dígitos visualmente distintos criam bacias de atração bem separadas na paisagem de energia, reduzindo interferência entre memórias e tornando a recuperação mais robusta.",
    },
    {
        "title": "Pseudo-inversa de Penrose-Moore",
        "text": "A regra de Hebb clássica colapsava todos os padrões para o mesmo atrator em dígitos correlacionados. A pseudo-inversa minimiza o erro euclidiano e força cada dígito a ser um atrator independente.",
    },
    {
        "title": "Convergência Assíncrona",
        "text": "Neurônios são atualizados um por vez em ordem aleatória, garantindo que a energia de Lyapunov sempre decresce e a rede nunca oscila entre dois estados.",
    },
    {
        "title": "Diagonal Nula em W",
        "text": "Nenhum neurônio possui autoconexão. Sem esse zero, o neurônio repetiria seu próprio estado ignorando o esforço coletivo da rede, criando uma câmara de eco matemática.",
    },
    {
        "title": "Recuperação com Ruído",
        "text": "Qualquer entrada corrompida dentro da bacia de atração de um padrão converge deterministicamente para a memória original, como uma bola rolando para o fundo de um vale de energia.",
    },
]


def get_runtime() -> tuple[HopfieldNetwork, dict[str, np.ndarray]]:
    if not WEIGHTS_PATH.exists() or not PATTERNS_PATH.exists():
        train_model()

    learned_patterns = load_saved_patterns()
    network = HopfieldNetwork(IMAGE_SIZE * IMAGE_SIZE)
    network.load(str(WEIGHTS_PATH))

    return network, learned_patterns


def stable_noise_seed(pattern: np.ndarray, noise_ratio: float) -> int:
    digest = hashlib.sha256(pattern.tobytes() + str(noise_ratio).encode("ascii")).digest()

    return int.from_bytes(digest[:8], "big")


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/technical-cards")
def technical_cards():
    return jsonify({"cards": TECHNICAL_CARDS})


@app.post("/api/recover")
def recover():
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image")

    if not isinstance(image_data, list) or len(image_data) != IMAGE_SIZE * IMAGE_SIZE:
        return jsonify({"error": "A imagem deve conter 784 valores em escala de cinza."}), 400

    image = Image.fromarray(
        np.array(image_data, dtype=np.uint8).reshape((IMAGE_SIZE, IMAGE_SIZE)),
        mode="L",
    )
    input_pattern = image_to_pattern(image)
    noise_ratio = float(payload.get("noiseRatio") or 0)
    noise_ratio = min(max(noise_ratio, 0), 0.45)
    recovery_input = (
        add_noise(input_pattern, noise_ratio, stable_noise_seed(input_pattern, noise_ratio))
        if noise_ratio > 0
        else input_pattern
    )

    network, learned_patterns = get_runtime()
    recovered_symbol, selected_pattern = closest_pattern(
        network.recover(recovery_input),
        learned_patterns,
    )

    return jsonify(
        {
            "binarized": pattern_to_matrix(recovery_input),
            "recovered": pattern_to_matrix(selected_pattern),
            "symbol": recovered_symbol,
        }
    )


@app.get("/api/samples/<digit>")
def samples(digit: str):
    if digit not in {"0", "3", "5", "7", "9"}:
        return jsonify({"error": "Informe um dos dígitos treinados: 0, 3, 5, 7 ou 9."}), 400

    symbols, sample_patterns = load_saved_sample_bank()
    selected = [
        pattern_to_matrix(pattern)
        for symbol, pattern in zip(symbols, sample_patterns)
        if str(symbol) == digit
    ][:12]

    return jsonify({"digit": digit, "samples": selected})


@app.post("/api/noise")
def noise_demo():
    if "image" not in request.files:
        return jsonify({"error": "Envie um arquivo no campo image."}), 400

    image_bytes = BytesIO(request.files["image"].read())

    with Image.open(image_bytes) as image:
        input_pattern = image_to_pattern(image)

    network, learned_patterns = get_runtime()
    recovered_pattern = network.recover(input_pattern)

    return jsonify(
        {
            "binarized": pattern_to_matrix(input_pattern),
            "recovered": pattern_to_matrix(recovered_pattern),
            "symbol": closest_symbol(recovered_pattern, learned_patterns),
        }
    )


if __name__ == "__main__":
    get_runtime()
    app.run(debug=True)
