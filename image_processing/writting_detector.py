import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# size equations are drawn at in the training data (width, height)
EQUATION_SIZE = (496, 369)
# image size the transformer and BiLSTM take in (width, height)
MODEL_INPUT_SIZE = (512, 384)

class Detector:

    def paper_mask(self, image):
        '''White where the paper is, black everywhere else.'''
        blurred = cv2.GaussianBlur(image, (5, 5), 0)

        # white = low saturation + bright (any hue)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        lower_white = np.array([0, 0, 150])
        upper_white = np.array([179, 60, 255])
        mask = cv2.inRange(hsv, lower_white, upper_white)

        # fill the holes the writing makes
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    def detect_paper(self, mask, min_area_ratio=0.1):
        '''
        Finds the paper in the mask from paper_mask (can be just part of the paper).
        Returns the outline of the biggest white area, or None if it's too small.
        '''
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            return None

        outline = max(contours, key=cv2.contourArea)
        min_area = min_area_ratio * mask.shape[0] * mask.shape[1]
        if cv2.contourArea(outline) < min_area:
            return None
        return outline

    def flatten_paper(self, image, outline):
        # smallest rotated rectangle around the paper: center, size, angle
        (cx, cy), (w, h), angle = cv2.minAreaRect(outline)

        # rotate the whole image so the paper is straight
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rotated = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))

        # cut out the paper
        return cv2.getRectSubPix(rotated, (int(w), int(h)), (cx, cy))

    def black_white_img(self, paper):
        '''Turn the flattened paper into a clean black and white image.'''
        gray = cv2.cvtColor(paper, cv2.COLOR_BGR2GRAY)

        # adaptive threshold handles uneven lighting / shadows on the page
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 21, 10)

    def to_tensor(self, img):
        '''Same as torchvision ToTensor: RGB image -> (3, H, W) tensor, values 0-1'''
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def prepare_for_cnn(self, writing, min_area=15):

        # ink becomes white, then each blob of ink is one symbol
        _, binary = cv2.threshold(writing, 200, 255, cv2.THRESH_BINARY_INV)
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

        boxes = []
        for i in range(1, count):  # 0 is the background
            x, y, w, h, area = stats[i]
            if area >= min_area:  # skip specks of noise
                boxes.append((x, y, w, h))
        boxes.sort()  # sorts by x, so left to right

        symbols = []
        for x, y, w, h in boxes:
            crop = Image.fromarray(writing[y:y + h, x:x + w]).convert("RGB")
            crop = crop.resize((64, 64), Image.BILINEAR)
            symbols.append(self.to_tensor(crop))

        if len(symbols) == 0:
            return None
        return torch.stack(symbols)

    def prepare_for_transformer_bilstm(self, writing):
        
        # crop to the writing
        _, binary = cv2.threshold(writing, 200, 255, cv2.THRESH_BINARY_INV)
        ink = cv2.findNonZero(binary)
        if ink is None:
            return None
        x, y, w, h = cv2.boundingRect(ink)
        equation = writing[y:y + h, x:x + w]

        # resize to the size of the training equations, keeping its shape
        scale = min(EQUATION_SIZE[0] / w, EQUATION_SIZE[1] / h)
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        equation = cv2.resize(equation, new_size, interpolation=cv2.INTER_LINEAR)
        equation = self.to_tensor(Image.fromarray(equation).convert("RGB"))

        # add a white border to center it in a 512x384 image
        width, height = MODEL_INPUT_SIZE
        _, eq_h, eq_w = equation.shape
        pad_left = (width - eq_w) // 2
        pad_top = (height - eq_h) // 2
        pad_right = width - eq_w - pad_left
        pad_bottom = height - eq_h - pad_top

        model_input = F.pad(equation, (pad_left, pad_right, pad_top, pad_bottom), value=1)
        return model_input.unsqueeze(0)  # add batch dimension
