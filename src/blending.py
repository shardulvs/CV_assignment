import cv2
import numpy as np

def create_mask(img):
    """Creates a binary mask of the image (non-black pixels)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    return mask

def linear_blending(img1, img2):
    """
    Blends two images using linear blending / feathering.
    Assumes images are on the same canvas size.
    """
    # Create masks
    mask1 = create_mask(img1)
    mask2 = create_mask(img2)
    
    # Convert to float for blending
    img1_f = img1.astype(np.float32)
    img2_f = img2.astype(np.float32)
    
    # Distance transform for feathering
    # This calculates distance to the nearest zero pixel (nearest boundary)
    dist1 = cv2.distanceTransform(mask1, cv2.DIST_L2, 5)
    dist2 = cv2.distanceTransform(mask2, cv2.DIST_L2, 5)
    
    # Normalize distances
    max_dist1 = np.max(dist1)
    max_dist2 = np.max(dist2)
    
    if max_dist1 > 0: dist1 = dist1 / max_dist1
    if max_dist2 > 0: dist2 = dist2 / max_dist2

    # Calculate weights
    # Where both exist, weight is proportional to distance from edge
    sum_dist = dist1 + dist2
    sum_dist[sum_dist == 0] = 1 # Avoid division by zero
    
    alpha1 = dist1 / sum_dist
    alpha2 = dist2 / sum_dist
    
    # Expand dims to match image channels
    alpha1 = np.dstack([alpha1, alpha1, alpha1])
    alpha2 = np.dstack([alpha2, alpha2, alpha2])
    
    # Blend
    blended = img1_f * alpha1 + img2_f * alpha2
    
    return blended.astype(np.uint8)

def blend_multiple_images(images):
    """
    Blends multiple images using distance transform weighting.
    images: List of images (same size, pre-warped to canvas).
    """
    if not images:
        return None
    
    # Initialize accumulators
    accum_img = np.zeros_like(images[0], dtype=np.float32)
    accum_weight = np.zeros(images[0].shape[:2], dtype=np.float32)
    
    for img in images:
        # Create mask and weight
        mask = create_mask(img)
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        
        # Normalize weight (optional, but helps keeping values reasonable)
        # max_d = np.max(dist)
        # if max_d > 0: dist = dist / max_d
        
        # Add to accumulators
        # Expand dist to 3 channels
        dist_3c = np.dstack([dist, dist, dist])
        
        accum_img += img.astype(np.float32) * dist_3c
        accum_weight += dist
        
    # Normalize
    # Avoid division by zero
    accum_weight[accum_weight == 0] = 1
    
    # Expand weight to 3 channels for division
    accum_weight_3c = np.dstack([accum_weight, accum_weight, accum_weight])
    
    final_img = accum_img / accum_weight_3c
    
    return final_img.astype(np.uint8)

def simple_overlay(img1, img2):
    """
    Simple overlay: Places img2 on top of img1 where img2 has content.
    """
    mask2 = create_mask(img2)
    mask2_inv = cv2.bitwise_not(mask2)
    
    # Black-out the area of logo in ROI
    img1_bg = cv2.bitwise_and(img1, img1, mask=mask2_inv)
    
    # Take only region of logo from logo image.
    img2_fg = cv2.bitwise_and(img2, img2, mask=mask2)
    
    # Put logo in ROI and modify the main image
    dst = cv2.add(img1_bg, img2_fg)
    
    return dst
