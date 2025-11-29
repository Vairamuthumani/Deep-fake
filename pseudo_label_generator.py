#!/usr/bin/env python3

import os
import sys
import argparse
import dlib
import cv2
import numpy as np
from tqdm import tqdm
import json
import glob
from sklearn.cluster import KMeans
from lib.vaf_util import (
    get_crops_landmarks,
    classify_eyes_open,
    classify_mouth_open,
    generate_convex_mask,
    new_size,
    generate_law_filters,
    preprocess_image,
    filter_image,
    compute_energy,
    MOUTH_LM,
    LEYE_LM,
    REYE_LM,
)

def args_func():
    parser = argparse.ArgumentParser()
    parser.add_argument('--unlabeled_data_path', type=str, help='The path of unlabeled data.',
                        default=r'E:\PHASE 1\PHASE 1\Unsupervised_DF_Detection-main')
    parser.add_argument('--face_detector_path', type=str, help='The path of shape_predictor_68_face_landmarks.dat.',
                        default=r'E:\PHASE 1\PHASE 1\Unsupervised_DF_Detection-main\shape_predictor_68_face_landmarks.dat')
    parser.add_argument('--output_path', type=str, help='The path of output files.',
                        default=r'E:\PHASE 1\PHASE 1\Unsupervised_DF_Detection-main')
    args = parser.parse_args()
    return args

def load_face_detector(face_detector_path):
    if not os.path.isfile(face_detector_path):
        print("Could not find shape_predictor_68_face_landmarks.dat at:", face_detector_path)
        sys.exit(1)
    face_detector = dlib.get_frontal_face_detector()
    sp68 = dlib.shape_predictor(face_detector_path)
    return face_detector, sp68

# laws texture
LAW_MASKS = generate_law_filters()

def extract_features_mask(img, mask):
    """Computes law texture features for masked area of image."""
    preprocessed_img = preprocess_image(img, size=15)
    law_images = filter_image(preprocessed_img, LAW_MASKS)
    law_energy = compute_energy(law_images, 10)

    energy_features_list = []
    for _, energy in law_energy.items():
        # extract features for mask
        energy_masked = energy[np.where(mask != 0)]
        if energy_masked.size == 0:
            energy_features_list.append(0.0)
            continue
        energy_feature = np.mean(energy_masked, dtype=np.float32)
        energy_features_list.append(float(energy_feature))

    return np.asarray(energy_features_list, dtype=np.float32)

def extract_features_eyes(landmarks, face_crop, scale=256):
    l_eye_marks = landmarks[LEYE_LM]
    r_eye_marks = landmarks[REYE_LM]
    # generate_convex_mask expects (shape, xs, ys) — keep same order as original util expects
    l_eye_mask = generate_convex_mask(face_crop[..., 0].shape, l_eye_marks[..., 0], l_eye_marks[..., 1])
    r_eye_mask = generate_convex_mask(face_crop[..., 0].shape, r_eye_marks[..., 0], r_eye_marks[..., 1])
    eye_mask = np.logical_or(l_eye_mask, r_eye_mask).astype(np.uint8)
    if np.sum(eye_mask) < 10:
        return None
    return extract_features_mask(face_crop, eye_mask)

def extract_features_mouth(landmarks, face_crop, scale=200):
    mouth_marks = landmarks[MOUTH_LM]
    mouth_mask = generate_convex_mask(face_crop[..., 0].shape, mouth_marks[..., 0], mouth_marks[..., 1])
    mouth_mask = mouth_mask.astype(np.uint8)

    out_size = new_size(face_crop.shape[1], face_crop.shape[0], large_dim=scale)
    mouth_mask = cv2.resize(mouth_mask, (out_size[1], out_size[0]), interpolation=cv2.INTER_NEAREST)
    face_crop = cv2.resize(face_crop, (out_size[1], out_size[0]), interpolation=cv2.INTER_LINEAR)

    mouth_idxs = np.where(mouth_mask != 0)
    if len(mouth_idxs[0]) == 0:
        return None

    img_intensity = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
    mouth_values = img_intensity[mouth_idxs].reshape(-1, 1).astype(np.float32)

    # if not enough pixels, skip
    if mouth_values.shape[0] < 2:
        return None

    kmeans = KMeans(n_clusters=2, random_state=0).fit(mouth_values)
    kmeans_pred = kmeans.predict(mouth_values)
    cluster_centers = kmeans.cluster_centers_.squeeze()
    bright_cluster = int(np.argmax(cluster_centers))
    mouth_idxs_array = np.vstack(mouth_idxs)

    # select indices belonging to bright cluster
    selected_idx_positions = np.where(kmeans_pred == bright_cluster)[0]
    if selected_idx_positions.size == 0:
        return None

    teeth_mask = np.zeros_like(mouth_mask)
    selected_rows = mouth_idxs_array[0, selected_idx_positions]
    selected_cols = mouth_idxs_array[1, selected_idx_positions]
    teeth_mask[selected_rows, selected_cols] = 1
    teeth_mask = np.logical_and(mouth_mask, teeth_mask).astype(np.uint8)

    num_pix = np.sum(teeth_mask)
    total_pix = np.sum(mouth_mask)
    if total_pix <= 0:
        return None

    percentage = num_pix / float(total_pix)
    if percentage < 0.01:
        return None

    return extract_features_mask(face_crop, teeth_mask)

def extract_vaf(face_crop_list, landmarks_list, scale=256):
    feature_vector = None
    # use first face only (as original script)
    landmarks = landmarks_list[0].copy()
    face_crop = face_crop_list[0]

    features_eyes = extract_features_eyes(landmarks, face_crop, scale=scale)
    features_mouth = extract_features_mouth(landmarks, face_crop, scale=scale)

    if features_eyes is not None and features_mouth is not None:
        feature_vector = np.concatenate((features_eyes, features_mouth)).astype(np.float32)
    else:
        feature_vector = None

    valid_segmentation = feature_vector is not None
    return feature_vector, valid_segmentation

def main():
    args = args_func()
    unlabeled_data_path = args.unlabeled_data_path
    face_detector_path = args.face_detector_path
    output_path = args.output_path

    # Load Unlabeled Data - only images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    all_files = glob.glob(os.path.join(unlabeled_data_path, '*'))
    unlabeled_data_list = [f for f in all_files if os.path.splitext(f.lower())[1] in image_extensions]

    face_detector, sp68 = load_face_detector(face_detector_path)

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    vaf_list = []
    img_name_list = []
    total_files = len(unlabeled_data_list)

    with tqdm(total=total_files, desc='Extracting VAF', unit='file') as pbar:
        for process_data in unlabeled_data_list:
            img_name = os.path.basename(process_data)
            img = cv2.imread(process_data)
            if img is None:
                print(f"Could not open image file: {process_data}")
                pbar.update(1)
                continue

            # convert BGR -> RGB (if using cv2)
            try:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            except:
                # if conversion fails, continue
                print(f"Color conversion failed for: {process_data}")
                pbar.update(1)
                continue

            face_crops, landmarks = get_crops_landmarks(face_detector, sp68, img)
            if len(landmarks) == 0 or len(face_crops) == 0:
                print(f"No face detected in: {process_data}")
                pbar.update(1)
                continue

            vaf, valid_seg = extract_vaf(face_crops, landmarks, scale=256)
            if not valid_seg or vaf is None:
                print(f"Skipping {img_name}: invalid segmentation or features")
                pbar.update(1)
                continue

            vaf_list.append(vaf)
            img_name_list.append(img_name)
            pbar.update(1)

    if len(vaf_list) == 0:
        print("No valid features were extracted. Exiting.")
        return

    vaf_array = np.stack(vaf_list, axis=0)
    # If all zero / constant features, KMeans might fail. Try-check variance
    if np.all(np.std(vaf_array, axis=0) == 0):
        print("All features are constant; cannot cluster. Exiting.")
        return

    cluster_label = KMeans(n_clusters=2, init='k-means++', random_state=0).fit_predict(vaf_array)

    data = list(zip(img_name_list, cluster_label))
    print("Clustering results (sample):", data[:10])

    video_label_counts = {}
    for image, label in data:
        video_name = image.split("_")[0]
        video_label_counts.setdefault(video_name, {})
        video_label_counts[video_name][label] = video_label_counts[video_name].get(label, 0) + 1

    video_pseudo_labels = {
        video: max(label_counts, key=label_counts.get) for video, label_counts in video_label_counts.items()
    }

    pseudo_video = [{"video name": video, "video label": int(label)} for video, label in video_pseudo_labels.items()]

    image_pseudo_label_dict = {}
    # iterate only over actual image files in unlabeled_data_path
    for filename in os.listdir(unlabeled_data_path):
        if os.path.splitext(filename.lower())[1] not in image_extensions:
            continue
        video_name = filename.split('_')[0]
        label = None
        for video in pseudo_video:
            if video['video name'] == video_name:
                label = video['video label']
                break
        if label is not None:
            image_pseudo_label_dict[filename] = str(label)

    output_file = 'image_pseudo_labels.json'
    with open(os.path.join(output_path, output_file), 'w') as f:
        json.dump(image_pseudo_label_dict, f, indent=4)

    print(f"Pseudo labels written to: {os.path.join(output_path, output_file)}")

if __name__ == '__main__':
    main()
