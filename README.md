
# Translating Handwritten Equations

This project uses computer vision and deep learning to translate images of handwritten mathematical equations into LaTeX. Three model architectures are implemented and compared: CNN, BiLSTM, and Transformer.

## Overview

Handwritten mathematical equations are processed and converted into machine-readable LaTeX expressions. The project explores different approaches to mathematical symbol recognition and sequence prediction using PyTorch and PyTorch Lightning.

## Dataset

The models are trained on the CROHME 2023 dataset (Competition on Recognition of Online Handwritten Mathematical Expressions), which contains handwritten mathematical expressions and their corresponding annotations.

## Model Architectures

### Convolutional Neural Network (CNN)

The handwritten equation is segmented into individual mathematical symbols. A CNN classifies each symbol, and the predictions are used to reconstruct the mathematical expression.

### Bidirectional Long Short-Term Memory (BiLSTM)

A CNN extracts features from the input image, which are passed into a recurrent network to predict the sequence of mathematical symbols. The model is trained using Connectionist Temporal Classification (CTC) loss.

### Transformer

A DenseNet-121 encoder extracts visual features from the handwritten equation. A Transformer decoder processes these features to generate the corresponding LaTeX expression.

## Model Evaluation

The models are evaluated using two metrics:

- **BLEU Score:** Measures the similarity between the predicted and expected LaTeX sequences.
- **Exact Match Rate:** Measures the percentage of predictions that exactly match the expected output.

## Repository Structure

```
.
├── data_prep/
│   ├── online_data_prep.ipynb   # Dataset preparation and preprocessing
│   └── crohme2lg.pl             # CROHME InkML → label graph converter
└── models/
    ├── cnn/                     # Symbol segmentation + CNN classification
    │   ├── hf_tokenizer.py      # Tokenizer used by the CNN pipeline
    │   └── results/             # Loss curves and saved tokenizer
    ├── bilstm/
    │   └── bilstm.ipynb         # BiLSTM implementation and training
    └── transformer/             # Transformer architecture and inference
```

## Requirements

- Python 3
- PyTorch and PyTorch Lightning
- Torchvision
- OpenCV
- Hugging Face Tokenizers
- NLTK
- Pillow
- Matplotlib

Install dependencies:

```bash
pip install torch torchvision lightning tokenizers nltk opencv-python pillow matplotlib tqdm
```

## Running the Project

Clone the repository:

```bash
git clone https://github.com/LalCelik/Translating-Handwritten-Equations.git
cd Translating-Handwritten-Equations
```

Place the CROHME 2023 InkML dataset in `TC11_CROHME23/INKML/`.

### CNN

```bash
cd models/cnn
python parse_and_cache.py
python segment_and_label_symbols.py
python train_script.py
python predict_and_render.py
```

### BiLSTM

Run `models/bilstm/bilstm.ipynb` in Google Colab.

### Transformer

Set `MODEL_PATH` in `runner.py` before running:

```bash
cd models/transformer
python runner.py
```

## Contributors

- Lal Celik
- Griffin Cooper
- Kaito Minami
