# Translating Handwritten Equations

Converts images of handwritten math equations into LaTeX. Final project for CS 4100: Artificial Intelligence.

## Overview

We trained and compared three models on the CROHME 2023 dataset, using PyTorch and PyTorch Lightning.

| Model | Location | Approach |
|---|---|---|
| Transformer | [`transformer-model/`](transformer-model/) | DenseNet-121 encoder + Transformer decoder |
| BiLSTM | [`BiLSTM.ipynb`](BiLSTM.ipynb) | CNN features + LSTM, trained with CTC loss |
| CNN | [`CNN_implementation/`](CNN_implementation/) | Splits the equation into symbols and classifies each one |

Models are evaluated with BLEU score and exact match rate.

## Inputs and Outputs

| Input | Output |
|---|---|
| Image of a handwritten equation | Predicted LaTeX string |

## Requirements

```bash
pip install torch torchvision lightning tokenizers nltk opencv-python pillow matplotlib tqdm
```

Put the CROHME 2023 InkML files in `TC11_CROHME23/INKML/`.

## Run

**Transformer** (set `MODEL_PATH` in `runner.py` first):

```bash
cd transformer-model
python runner.py
```

**CNN** (more details on the `lal-try` branch):

```bash
cd CNN_implementation/cnn_model
python parse_and_cache.py
python segment_and_label_symbols.py
python train_script.py
python predict_and_render.py
```

**BiLSTM:** run `BiLSTM.ipynb` in Google Colab.

## Contributors

Lal Celik, Griffin Cooper, Kaito Minami
