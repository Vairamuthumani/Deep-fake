# -*- coding: utf-8 -*-
"""
Created on Tue Oct 22 07:37:13 2024

@author: Team1
"""

import cv2

def get_image_size(image_path):
    # Load the image
    img = cv2.imread(image_path)

    # Check if the image was loaded successfully
    if img is None:
        print(f"Could not open image file: {image_path}")
        return None

    # Get the dimensions
    height, width, channels = img.shape
    return width, height

if __name__ == "__main__":
    image_path = r'E:\Phase 1\1\data\frames\410_frame459.jpg'   # Update to your image path
    size = get_image_size(image_path)

    if size:
        width, height = size
        print(f"Image Width: {width} pixels, Height: {height} pixels")
