import cv2
import matplotlib.pyplot as plt
import numpy as np

def load_image(path):
    """Loads an image from the specified path."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found at {path}")
    return img

def save_image(path, img):
    """Saves an image to the specified path."""
    cv2.imwrite(path, img)

def show_image(img, title="Image", cmap=None):
    """Displays an image using matplotlib."""
    if len(img.shape) == 3:
        # Convert BGR to RGB for matplotlib
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = img
        cmap = 'gray'
    
    plt.figure(figsize=(10, 10))
    plt.imshow(img_rgb, cmap=cmap)
    plt.title(title)
    plt.axis('off')
    plt.show()

def resize_image(img, scale_percent=50):
    """Resizes an image by a percentage."""
    width = int(img.shape[1] * scale_percent / 100)
    height = int(img.shape[0] * scale_percent / 100)
    dim = (width, height)
    return cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
