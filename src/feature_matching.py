import cv2
import numpy as np

def match_features(desc1, desc2, ratio=0.75):
    """
    Matches features between two images using FLANN based matcher and Lowe's ratio test.
    
    Args:
        desc1: Descriptors of the first image.
        desc2: Descriptors of the second image.
        ratio: Ratio test threshold.
        
    Returns:
        good_matches: List of good matches (DMatch objects).
    """
    # FLANN parameters
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)   # or pass empty dictionary
    
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    # k=2 for k-nearest neighbors
    matches = flann.knnMatch(desc1, desc2, k=2)
    
    # Apply ratio test
    good_matches = []
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good_matches.append(m)
            
    return good_matches
