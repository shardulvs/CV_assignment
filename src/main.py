import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from utils import load_image, save_image, show_image, resize_image
from feature_extraction import detect_features
from feature_matching import match_features
from homography import compute_homography
from warping import get_corners, get_warped_bounds, warp_image
from blending import blend_multiple_images, simple_overlay

def crop_black_borders(img):
    """Crops the black borders from the image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return img
        
    # Find the bounding rectangle of the largest contour
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    return img[y:y+h, x:x+w]

def main():
    # 1. Data Collection
    image_dir = "input_images"
    image_paths = [os.path.join(image_dir, f) for f in ["1.jpg", "2.jpg", "3.jpg"]]
    
    print("Loading images...")
    images = []
    for p in image_paths:
        img = load_image(p)
        # Resize for faster processing (optional, adjusting to 800px width max)
        if img.shape[1] > 1000:
            scale = 1000 / img.shape[1] * 100
            img = resize_image(img, scale)
        images.append(img)

    img_left = images[0]
    img_center = images[1]
    img_right = images[2]
    
    # 2. Stitching Pipeline
    
    print("Detecting features...")
    kp_left, desc_left = detect_features(img_left)
    kp_center, desc_center = detect_features(img_center)
    kp_right, desc_right = detect_features(img_right)
    
    print(f"Features: Left: {len(kp_left)}, Center: {len(kp_center)}, Right: {len(kp_right)}")
    
    print("Matching features...")
    matches_lc = match_features(desc_left, desc_center)
    matches_rc = match_features(desc_right, desc_center)
    
    print(f"Matches (Left-Center): {len(matches_lc)}")
    print(f"Matches (Right-Center): {len(matches_rc)}")
    
    # Visualization of matches (optional, for report)
    # img_matches_lc = cv2.drawMatches(img_left, kp_left, img_center, kp_center, matches_lc[:50], None)
    # save_image("output/matches_left_center.jpg", img_matches_lc)
    
    print("Computing Homographies...")
    # H_lc maps points from Left to Center
    H_lc, status_lc = compute_homography(kp_left, kp_center, matches_lc)
    
    # H_rc maps points from Right to Center
    H_rc, status_rc = compute_homography(kp_right, kp_center, matches_rc)
    
    if H_lc is None or H_rc is None:
        print("Error: Could not compute homography. Ensure sufficient overlap.")
        return

    print("Calculating Canvas Size...")
    # Get bounds of warped images in Center's coordinate system
    min_x_l, min_y_l, max_x_l, max_y_l = get_warped_bounds(img_left, H_lc)
    min_x_r, min_y_r, max_x_r, max_y_r = get_warped_bounds(img_right, H_rc)
    
    # Center image bounds (identity transform)
    h_c, w_c = img_center.shape[:2]
    min_x_c, min_y_c, max_x_c, max_y_c = 0, 0, w_c, h_c
    
    # Global bounds
    min_x = min(min_x_l, min_x_r, min_x_c)
    min_y = min(min_y_l, min_y_r, min_y_c)
    max_x = max(max_x_l, max_x_r, max_x_c)
    max_y = max(max_y_l, max_y_r, max_y_c)
    
    # Calculate offset to shift to positive coordinates
    offset_x = -min_x
    offset_y = -min_y
    offset = (offset_x, offset_y)
    
    # Calculate final canvas size
    canvas_w = int(np.round(max_x - min_x))
    canvas_h = int(np.round(max_y - min_y))
    canvas_shape = (canvas_w, canvas_h)
    
    print(f"Canvas Size: {canvas_shape}")
    
    print("Warping Images...")
    # Warp Left to Canvas
    warped_left = warp_image(img_left, H_lc, canvas_shape, offset)
    
    # Warp Center to Canvas (Identity H, but still need translation)
    H_identity = np.eye(3, dtype=np.float32)
    warped_center = warp_image(img_center, H_identity, canvas_shape, offset)
    
    # Warp Right to Canvas
    warped_right = warp_image(img_right, H_rc, canvas_shape, offset)
    
    save_image("output/warped_left.jpg", warped_left)
    save_image("output/warped_center.jpg", warped_center)
    save_image("output/warped_right.jpg", warped_right)

    # 3. Artifact Mitigation & Seamless Blending
    print("Blending Images...")
    
    # Method 1: Naive Stitch (Direct Overlay) for comparison
    # We can just add them up, but overlaps will be super bright. 
    # Better naive: Center on top of Left on top of Right?
    # Or just use the max value?
    naive_stitch = warped_center.copy()
    mask_l = (cv2.cvtColor(warped_left, cv2.COLOR_BGR2GRAY) > 0)
    naive_stitch[mask_l] = warped_left[mask_l] # Overwrite with left
    mask_r = (cv2.cvtColor(warped_right, cv2.COLOR_BGR2GRAY) > 0)
    naive_stitch[mask_r] = warped_right[mask_r] # Overwrite with right
    # Note: This is order dependent and will show seams clearly.
    
    save_image("output/naive_stitch.jpg", naive_stitch)
    
    # Method 2: Seamless Blending (Weighted)
    final_panorama = blend_multiple_images([warped_left, warped_center, warped_right])
    
    print("Cropping and Finalizing...")
    final_panorama_cropped = crop_black_borders(final_panorama)
    
    save_image("output/final_panorama.jpg", final_panorama)
    save_image("output/final_panorama_cropped.jpg", final_panorama_cropped)
    
    print("Done! Results saved to 'output/' directory.")

if __name__ == "__main__":
    main()
