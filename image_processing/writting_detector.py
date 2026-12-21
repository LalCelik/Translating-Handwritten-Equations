import cv2
import numpy as np

class Detector:

    def detect_paper(self, image, min_area_ratio=0.1):
        '''
        - Black and white
        - edge detection
        - rectangle contour

        Returns the 4 corners of the paper as a (4, 2) float32 array
        (in contour order, starting corner not fixed), or None if not found.
        '''
        # black and white + blur
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # detect paper edges
        edges = cv2.Canny(blurred, 50, 150)
        # close small gaps in the paper's outline
        # edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

        # rectangle contour
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = min_area_ratio * image.shape[0] * image.shape[1]

        for c in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(c) < min_area:
                break

            #check it obj is a rectage shape
            perimeter = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * perimeter, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return approx.reshape(4, 2).astype(np.float32)
        return None

    def flatten_paper(self, image, corners):
        '''flatten the detected paper -> rotate it straight, then crop it out.
        Corners can be in any order'''
        # smallest rotated rectangle around the paper: center, size, angle
        (cx, cy), (w, h), angle = cv2.minAreaRect(corners)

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
