import cv2
import numpy as np
import dlib
from lib.vaf_util import get_crops_landmarks
from pseudo_label_generator import extract_vaf  # Ensure correct path to your utilities

def load_face_detector(face_detector_path):
    face_detector = dlib.get_frontal_face_detector()
    sp68 = dlib.shape_predictor(face_detector_path)
    return face_detector, sp68

def process_image(image_path, face_detector, sp68):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not open image file: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    face_crops, landmarks = get_crops_landmarks(face_detector, sp68, img)
    if len(landmarks) == 0:
        raise ValueError(f"No face detected in image file: {image_path}")
    
    vaf, valid_seg, flag = extract_vaf(face_crops, landmarks, scale=256)
    return vaf, valid_seg, flag

if __name__ == "__main__":
    face_detector_path = 'C:\\Users\\Team1\\Documents\\Phase 1\\1\\Unsupervised_DF_Detection-main\\Unsupervised_DF_Detection-main\\shape_predictor_68_face_landmarks.dat'
    image_path1 = r'E:\rag\frames\01_02__outside_talking_still_laughing__YVGY8LOK_frame630.jpg'  # Update to your image paths
    image_path2 = r'C:\Users\Team1\Documents\Phase 1\Dataset\Celeb-DF\test\enhanced_images\enhanced_image_0013.jpg'  # Update to your image paths

    face_detector, sp68 = load_face_detector(face_detector_path)

    try:
        vaf1, valid_seg1, flag1 = process_image(image_path1, face_detector, sp68)
        print(f"VAF of Image 1: {vaf1}, Valid Segmentation: {valid_seg1}, Flag: {flag1}")

        vaf2, valid_seg2, flag2 = process_image(image_path2, face_detector, sp68)
        print(f"VAF of Image 2: {vaf2}, Valid Segmentation: {valid_seg2}, Flag: {flag2}")

    except ValueError as e:
        print(e)
