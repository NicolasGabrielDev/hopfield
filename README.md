# Rede de Hopfield para Dígitos

Projeto acadêmico que demonstra uma Rede de Hopfield como memória associativa para dígitos manuscritos.

A aplicação permite desenhar um dígito em uma grade `28x28`, adicionar ruído e ver para qual padrão treinado a rede converge.

## Tecnologias

- Python
- Flask
- NumPy
- Pillow
- HTML, CSS e JavaScript puro

## Dígitos treinados

```text
0, 3, 5, 7, 9
```

## Estrutura

```text
app.py          # API Flask e servidor web
main.py         # Treinamento e salvamento do modelo
hopfield.py     # Rede de Hopfield
patterns.py     # Leitura do dataset e conversão das imagens
static/         # Interface web
requirements.txt
```

## Dataset

O projeto espera um arquivo `.npy` na raiz com imagens `28x28` e seus rótulos.

Arquivos aceitos:

```text
CompleteDataSet_testing_tuples.npy
CompleteDataSet_training_tuples.npy
CompleteDataSet_validation_tuples.npy
CompleteDataSet_tuples.npy
```

O dataset não deve ser versionado no Git, pois pode ser grande.

## Como executar

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
python app.py
```

Acesse:

```text
http://127.0.0.1:5000
```

## Como usar

1. Desenhe um dos dígitos treinados.
2. Ajuste o ruído, se quiser.
3. Clique em `Recuperar`.
4. Compare a entrada, a versão binária e o padrão recuperado.

## Observações

- Os pesos treinados são salvos em `model/`.
- Se `model/` não existir, a aplicação tenta treinar automaticamente.
- Este projeto demonstra memória associativa, não classificação moderna de imagens.
- Antes de publicar, mantenha fora do Git: `CompleteDataSet_*.npy`, `model/`, `__pycache__/`, `.venv/` e `venv/`.
