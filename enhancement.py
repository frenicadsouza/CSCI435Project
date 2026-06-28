
import cv2
import numpy as np

def enhance_image(image):
    # Histogram equalisation for better contrast
    if len(image.shape) == 2:
        enhanced = cv2.equalizeHist(image)
    else:
        yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
        yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
        enhanced = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
    
    # Sharpening
    kernel = np.array([[0, -1, 0], [-1, 5,-1], [0, -1, 0]])
    enhanced = cv2.filter2D(enhanced, -1, kernel)
    
    # Denoise
    enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 5, 5, 7, 21)
    
    return enhanced
