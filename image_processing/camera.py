import os
import time

import cv2
import numpy as np

from writting_detector import Detector


class Camera:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index  # 0 = built-in webcam, 1+ = USB webcams
        self.cap = None
        self.detector = Detector()

    def start_camera(self):
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            print("Could not open the webcam (check the index or camera permissions)")
            exit(0)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def get_image(self):
        # Get one color frame from the webcam
        ok, color_image = self.cap.read()

        # Validate that the frame is valid
        if not ok:
            return False
        return color_image

    def take_image(self, writing, folder='scans'):
        # Press 's' to save the current paper scan to a file
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, time.strftime('scan_%Y%m%d_%H%M%S.png'))
        cv2.imwrite(path, writing)
        print('saved', path)

    def render(self):
        writing = None
        try:
            while True:
                color_image = self.get_image()
                if color_image is False:
                    continue

                display = color_image.copy()
                corners = self.detector.detect_paper(color_image)

                if corners is not None:
                    # outline the paper on the webcam view
                    cv2.polylines(display, [corners.astype(np.int32)], True, (0, 255, 0), 3)

                    paper = self.detector.flatten_paper(color_image, corners)
                    writing = self.detector.black_white_img(paper)
                    cv2.imshow('Paper', writing)

                cv2.namedWindow('Webcam', cv2.WINDOW_NORMAL)
                cv2.imshow('Webcam', display)

                key = cv2.waitKey(1)
                # Press 's' to save the last paper scan
                if key & 0xFF == ord('s') and writing is not None:
                    self.take_image(writing)
                # Press esc or 'q' to close the image window
                if key & 0xFF == ord('q') or key == 27:
                    cv2.destroyAllWindows()
                    break
        finally:
            self.cap.release()


if __name__ == "__main__":
    camera = Camera()
    camera.start_camera()
    camera.render()
