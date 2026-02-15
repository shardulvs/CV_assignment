# Image Stitching Pipeline

This project implements an image stitching pipeline to create a panorama from multiple overlapping images. It uses OpenCV, NumPy, and Matplotlib.

## Features
- **SIFT Feature Extraction**: Detects keypoints and descriptors.
- **Feature Matching**: Uses FLANN-based matcher with Lowe's ratio test.
- **Homography Estimation**: Uses RANSAC to robustly estimate the transformation matrix.
- **Warping**: Projects images onto a common coordinate system.
- **Seamless Blending**: Uses distance transform based linear blending to remove seams and handle exposure differences.
- **Modular Design**: Code is organized into separate modules for better maintainability.

## Setup

1. **Prerequisites**: Python 3.x installed.
2. **Create Virtual Environment** (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Place your input images in the `input_images/` directory. By default, the script looks for `1.jpg`, `2.jpg`, and `3.jpg`.
2. Run the main script:
   ```bash
   python src/main.py
   ```
3. The results will be saved in the `output/` directory:
   - `final_panorama.jpg`: The full stitched image.
   - `final_panorama_cropped.jpg`: The stitched image with black borders cropped.
   - `naive_stitch.jpg`: A simple overlay for comparison.
   - Warped individual images.

## Project Structure

```
.
├── input_images/       # Input images
├── output/             # Generated results
├── src/                # Source code
│   ├── main.py         # Entry point
│   ├── feature_extraction.py
│   ├── feature_matching.py
│   ├── homography.py
│   ├── warping.py
│   ├── blending.py
│   └── utils.py
├── requirements.txt    # Dependencies
└── README.md           # This file
```

## Logic Explanation

1. **Feature Detection**: We use SIFT (Scale-Invariant Feature Transform) to find distinctive keypoints in each image.
2. **Matching**: We match keypoints between the Left image and Center image, and the Right image and Center image. We filter bad matches using the ratio test (distance of best match < 0.75 * distance of second best match).
3. **Homography**: We compute the Homography matrix using RANSAC. This matrix defines how to warp pixels from the Left/Right image to align with the Center image.
4. **Warping**: We calculate the bounding box of the final panorama and warp all images into this new coordinate space.
5. **Blending**: To hide seams, we use a weighted average blending. The weight of a pixel is proportional to its distance from the nearest edge (Distance Transform). This ensures that pixels near the center of an image contribute more than pixels near the edge, creating a smooth transition.
```
