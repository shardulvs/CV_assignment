import cv2
import numpy as np

def detect_features(img):
    """
    Detects features and computes descriptors using SIFT.
    
    Args:
        img: Input image (BGR or Gray).
        
    Returns:
        keypoints: List of keypoints.
        descriptors: Descriptors corresponding to keypoints.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Initialize SIFT detector
    sift = cv2.SIFT_create()
    
    # Detect keypoints and compute descriptors
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    
    return keypoints, descriptors
