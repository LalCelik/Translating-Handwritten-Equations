import sys
from functools import lru_cache
from pathlib import Path

import cv2
import torch

sys.path.append("image_processing")
sys.path.append("models/cnn")
sys.path.append("models/transformer")

from camera import Camera
from writting_detector import Detector

CNN_CHECKPOINT = "symbol_model.ckpt"
CNN_LABELS_DIR = "data/symbols_labeled"
TRANSFORMER_WEIGHTS = "transformer_model.pt"
TRANSFORMER_TRAIN_TXT = "CACHED_CROHME/TXT/train"

detector = Detector()


# open webcam, shows the latex live, press space to use the paper scan
def get_camera_image(predict=None):
    camera = Camera()
    camera.start_camera()
    return camera.render(predict)


# load an image from the dataset instead of the camera
def get_dataset_image(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


# lru_cache = only load the model the first time, reuse it after
@lru_cache
def load_cnn():
    # import here so only the model you pick gets loaded (and a broken one doesnt crash the other)
    from train_cnn_model import CNNLit

    labels = []
    for folder in sorted(Path(CNN_LABELS_DIR).iterdir()):
        if folder.is_dir():
            labels.append(folder.name)

    # checkpoint = saved weights from training so we dont have to retrain
    model = CNNLit.load_from_checkpoint(CNN_CHECKPOINT, num_classes=len(labels))
    model.eval()
    return model, labels


# split into symbols and guess each one with the cnn
def run_cnn(writing):
    model, labels = load_cnn()
    symbols = detector.prepare_for_cnn(writing)
    if symbols is None:
        return ""

    with torch.no_grad():
        predictions = model(symbols).argmax(dim=1)

    tokens = []
    for index in predictions:
        label = labels[index]
        label = label.replace("_slash_", "/").replace("_mul_", "*").replace("Ġ", "")
        tokens.append(label)
    return " ".join(tokens)


@lru_cache
def load_transformer():
    # same thing, only load transformer stuff if we pick it
    from equation_tokenizer import EquationTokenizer
    from transformer_model import HandwritingRecognitionModel

    equations = []
    for path in sorted(Path(TRANSFORMER_TRAIN_TXT).glob("*.txt")):
        equations.append(path.read_text(encoding="utf-8").strip())

    tokenizer = EquationTokenizer()
    tokenizer.train(equations)

    model = HandwritingRecognitionModel(tokenizer.vocab_size, 256, 8, 1024, 0.3, 3)
    # load the trained weights that runner.py saved
    model.load_state_dict(torch.load(TRANSFORMER_WEIGHTS))
    model.eval()
    return model, tokenizer


# read the whole equation at once with the transformer
def run_transformer(writing):
    model, tokenizer = load_transformer()
    image = detector.prepare_for_transformer_bilstm(writing)
    if image is None:
        return ""
    return model.greedy_search(image, tokenizer)[0]


MODELS = {
    "c": run_cnn,
    "t": run_transformer,
}


if __name__ == "__main__":
    choice = input("Pick a model - [c]nn or [t]ransformer: ").strip().lower()
    if choice not in MODELS:
        print("Unknown choice:", choice)
        sys.exit(1)

    writing = get_camera_image(MODELS[choice])
    # writing = get_dataset_image("CACHED_CROHME/IMG/test/example.png")

    if writing is None:
        print("No image")
        sys.exit(0)

    print(MODELS[choice](writing))
