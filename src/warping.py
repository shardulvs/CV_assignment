import cv2
import numpy as np

def get_corners(img):
    """Returns the 4 corners of the image."""
    h, w = img.shape[:2]
    corners = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
    return corners

def get_warped_bounds(img, H):
    """
    Returns the bounding box (min_x, min_y, max_x, max_y) of the image after applying Homography H.
    """
    corners = get_corners(img)
    warped_corners = cv2.perspectiveTransform(corners, H)
    
    # Using axis 0 because shape is (4, 1, 2)
    # x coordinates are at index 0 of the last dimension, y at index 1
    # warped_corners is (4, 1, 2)
    
    xs = warped_corners[:, :, 0]
    ys = warped_corners[:, :, 1]
    
    min_x = np.min(xs)
    max_x = np.max(xs)
    min_y = np.min(ys)
    max_y = np.max(ys)
    
    return min_x, min_y, max_x, max_y

def warp_image(img, H, output_shape, offset=(0,0)):
    """
    Warps an image using H into a canvas of output_shape.
    offset is (tx, ty) translation to be applied during warp.
    """
    # Create translation matrix
    T = np.float32([[1, 0, offset[0]], [0, 1, offset[1]], [0, 0, 1]])
    
    # Combine translation with Homography
    H_final = T @ H
    
    warped_img = cv2.warpPerspective(img, H_final, output_shape)
    return warped_img
