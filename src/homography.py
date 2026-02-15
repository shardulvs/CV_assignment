import cv2
import numpy as np

def compute_homography(kp1, kp2, matches, reproj_thresh=4.0):
    """
    Computes the Homography matrix to transform points from image 1 to image 2.
    
    Args:
        kp1: Keypoints from the first image (source).
        kp2: Keypoints from the second image (destination).
        matches: List of good matches.
        reproj_thresh: RANSAC reprojection threshold.
        
    Returns:
        H: Homography matrix (3x3).
        status: Mask indicating inliers.
    """
    if len(matches) < 4:
        print("Not enough matches to compute homography.")
        return None, None

    # Extract location of good matches
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    
    # Compute Homography using RANSAC
    H, status = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, reproj_thresh)
    
    return H, status
