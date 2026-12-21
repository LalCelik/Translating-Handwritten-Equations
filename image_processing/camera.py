import io
import os
import time

import cv2
import numpy as np
from matplotlib.mathtext import math_to_image

from writting_detector import Detector

class Camera:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index  # 0 = built-in webcam, 1+ = USB webcams
        self.cap = None
        self.detector = Detector()

    def start_camera(self):
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            print("Could not open the webcam")
            exit(0)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def get_image(self):
        # Get one color frame from the webcam
        vaid, color_image = self.cap.read()

        # Validate that the frame is valid
        if not vaid:
            return False
        return color_image

    def take_image(self, writing, folder='scans'):
        # Press 's' to save the current paper scan to a file
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, time.strftime('scan_%Y%m%d_%H%M%S.png'))
        cv2.imwrite(path, writing)
        print('saved', path)

    def latex_image(self, latex):
        # draw the latex as an image, None if its not valid latex
        buffer = io.BytesIO()
        try:
            math_to_image(f"${latex}$", buffer, dpi=500, format="png")
        except ValueError:
            return None
        return cv2.imdecode(np.frombuffer(buffer.getvalue(), np.uint8), cv2.IMREAD_COLOR)

    def render(self, predict=None):
        writing = None
        frame_count = 0

        # titles + put the windows next to each other
        for i, title in enumerate(['Webcam', 'Paper mask', 'Paper scan']):
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, 480, 360)
            cv2.moveWindow(title, i * 500, 0)
        cv2.namedWindow('LaTeX')
        cv2.moveWindow('LaTeX', 0, 420)

        try:
            while True:
                color_image = self.get_image()
                if color_image is False:
                    continue

                display = color_image.copy()
                mask = self.detector.paper_mask(color_image)
                outline = self.detector.detect_paper(mask)
                cv2.imshow('Paper mask', mask)

                if outline is not None:
                    # outline the paper on the webcam view
                    cv2.polylines(display, [outline], True, (0, 255, 0), 3)

                    # rectangle around the paper (same one flatten_paper cuts out)
                    box = cv2.boxPoints(cv2.minAreaRect(outline)).astype(np.int32)
                    cv2.drawContours(display, [box], 0, (255, 0, 0), 2)

                    #show processed image
                    paper = self.detector.flatten_paper(color_image, outline)
                    writing = self.detector.black_white_img(paper)
                    cv2.imshow('Paper scan', writing)

                    # rerun the model every 15 frames so the video doesnt lag
                    if predict is not None and frame_count % 15 == 0:
                        latex_img = self.latex_image(predict(writing))
                        if latex_img is not None:
                            cv2.imshow('LaTeX', latex_img)

                frame_count += 1

                cv2.imshow('Webcam', display)

                key = cv2.waitKey(1)
                # Press space to use the last paper scan
                if key & 0xFF == ord(' ') and writing is not None:
                    cv2.destroyAllWindows()
                    return writing
                # Press 's' to save the last paper scan
                if key & 0xFF == ord('s') and writing is not None:
                    self.take_image(writing)
                # Press esc or 'q' to close the image window
                if key & 0xFF == ord('q') or key == 27:
                    cv2.destroyAllWindows()
                    return None
        finally:
            self.cap.release()

if __name__ == "__main__":
    camera = Camera()
    camera.start_camera()
    camera.render()
