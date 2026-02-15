# Assignment 1: Image Stitching Report

## Comparison

This report compares a "Naive Stitch" (simple overlay) with the final processed panorama using seamless blending.

### Naive Stitch
The naive stitch simply overlays the warped images on top of each other.
- **Issues**: Visible seams where images overlap. Sharp transitions in brightness/exposure. Ghosting or misalignment if the overlay order is arbitrary.

![Naive Stitch](output/naive_stitch.jpg)

### Final Processed Panorama
The final panorama uses a multi-stage pipeline including SIFT feature matching, RANSAC homography estimation, and distance-weighted blending.
- **Improvements**: Seams are effectively removed. Exposure differences are smoothed out across the overlap region. The result is a single cohesive image.

![Final Panorama](output/final_panorama_cropped.jpg)

## Methodology

### 1. Feature Extraction & Matching
We used **SIFT (Scale-Invariant Feature Transform)** to detect keypoints. SIFT is robust to scale and rotation changes.
Matches were found using a **FLANN-based matcher** (Fast Library for Approximate Nearest Neighbors), which is faster than brute-force for high-dimensional descriptors like SIFT.
**Lowe's Ratio Test** (ratio 0.75) was applied to discard ambiguous matches.

### 2. Geometric Transformation (Homography)
Using the matched points, we computed the **Homography matrix** (3x3) which maps the Left and Right images to the Center image's plane.
**RANSAC (Random Sample Consensus)** was used to robustly estimate the matrix, ignoring outliers (incorrect matches).

### 3. Warping & Blending
Images were warped into a common large canvas.
For blending, we implemented a **Weighted Linear Blending** based on the **Distance Transform**.
- A weight mask was created for each image, where the value of a pixel corresponds to its distance from the image boundary.
- In overlapping regions, the final pixel value is a weighted average of the source pixels.
- This ensures that the transition happens smoothly, minimizing visible seams.

### 4. Cleanup
The final result was cropped to remove excessive black borders generated during the warping process.
