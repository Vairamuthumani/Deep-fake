#!/usr/bin/env python3

import os
import argparse
import cv2
import numpy as np
import glob
from tqdm import tqdm
import json
from facenet_pytorch import MTCNN
import torch
from model import ECL
from scipy.stats import spearmanr
from data.transform import get_transforms
from lib.test_util import get_crop
from sklearn.cluster import KMeans
from collections import Counter
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from PIL import Image

def args_func():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_data_path', type=str, help='The path of test data.',
                        default=r'E:\PHASE 1\PHASE 1\Unsupervised_DF_Detection-main\video')
    parser.add_argument('--checkpoint_path', type=str, help='The path of trained encoder.',
                        default=r'E:\PHASE 1\PHASE 1\Unsupervised_DF_Detection-main\ckpt_epoch_1.pth')
    parser.add_argument('--output_json', type=str, default='50.json', help='output json file with video predictions')
    args = parser.parse_args()
    return args

def get_model(args, device):
    model = ECL()
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    # allow both 'model' or top-level state dict
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace("module.", "")
        new_state_dict[new_key] = v

    model.load_state_dict(new_state_dict, strict=False)
    model = model.to(device)
    model.eval()
    return model

def get_features(cropped_face, encoder, device):
    # cropped_face can be a PIL Image or numpy array (RGB)
    test_transform = get_transforms(name="val")
    if isinstance(cropped_face, np.ndarray):
        # assume BGR from cv2 -> convert to RGB
        img_rgb = cv2.cvtColor(cropped_face, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
    elif isinstance(cropped_face, Image.Image):
        pil_img = cropped_face
    else:
        # unsupported type
        return None

    input_tensor = test_transform(pil_img)  # expected to return tensor [C,H,W]
    if not isinstance(input_tensor, torch.Tensor):
        input_tensor = torch.tensor(input_tensor)

    input_tensor = input_tensor.unsqueeze(0).to(device, non_blocking=True)  # [1,C,H,W]

    with torch.no_grad():
        output, _ = encoder(input_tensor)

    output_np = output.cpu().numpy()  # shape [1, D]
    return output_np

def main():
    args = args_func()

    # Auto-detect device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    test_data_path = args.test_data_path
    test_data_list = glob.glob(os.path.join(test_data_path, '*'))
    video_extensions = ['.mp4', '.mkv', '.avi', '.mov']
    test_data_list = [file for file in test_data_list if os.path.splitext(file.lower())[1] in video_extensions]

    if len(test_data_list) == 0:
        print("No video files found in", test_data_path)
        return

    # Use detected device for MTCNN (if using GPU)
    mtcnn = MTCNN(device=device).eval()

    encoder = get_model(args, device)
    encoder.eval()
    features_total = []
    correlation_total = []
    total_files = len(test_data_list)

    with tqdm(total=total_files, desc='Processing files', unit='file') as pbar:
        for process_data in test_data_list:
            cap = cv2.VideoCapture(process_data)
            if not cap.isOpened():
                print("Could not open video:", process_data)
                pbar.update(1)
                continue

            video_name = os.path.splitext(os.path.basename(process_data))[0]

            video_with_features = []
            prev_face_descriptor = None
            correlation_sum = []

            v_len = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if v_len <= 0:
                # fallback - iterate until end
                frame_indices = None
            else:
                frame_indices = range(v_len)

            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1

                # use get_crop utility (which likely expects frame in BGR)
                cropped_face = get_crop(frame, mtcnn)
                if cropped_face is None:
                    continue
                output = get_features(cropped_face, encoder, device)
                if output is None:
                    continue

                video_with_features.append({"video_name": video_name, "features": output})

                if prev_face_descriptor is not None:
                    try:
                        correlation, _ = spearmanr(output[0], prev_face_descriptor[0])
                        if np.isnan(correlation):
                            correlation = 0.0
                    except Exception:
                        correlation = 0.0
                else:
                    correlation = 0.0

                prev_face_descriptor = output
                correlation_sum.append(correlation)

            # compute average correlation for this video (exclude zeros if desired)
            if len(correlation_sum) == 0:
                avg_corr = 0.0
            else:
                avg_corr = float(np.mean(correlation_sum))

            video_with_correlation = {"video_name": video_name, "correlation": avg_corr}

            features_total.extend(video_with_features)
            correlation_total.append(video_with_correlation)
            cap.release()
            pbar.update(1)

    if len(features_total) == 0:
        print("No features extracted from any video.")
        return

    # build feature matrix (one row per face crop)
    features = np.vstack([item['features'].reshape(-1) for item in features_total])

    # cluster frames (image-level)
    kmeans = KMeans(n_clusters=2, random_state=42)
    labels = kmeans.fit_predict(features)

    # Apply t-SNE to reduce dimensionality to 2D for visualization (may be slow for many samples)
    try:
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        reduced_features = tsne.fit_transform(features)
    except Exception as e:
        print("t-SNE failed (too many samples or other):", e)
        reduced_features = np.zeros((features.shape[0], 2))

    image_labels = {}
    for i, item in enumerate(features_total):
        video_id = item['video_name']
        cluster_label = int(labels[i])
        image_labels.setdefault(video_id, []).append(cluster_label)

    video_labels = {}
    for video_id, labels_list in image_labels.items():
        counter = Counter(labels_list)
        most_common_label = counter.most_common(1)[0][0]
        video_labels[video_id] = most_common_label

    video_correlation = {item["video_name"]: item["correlation"] for item in correlation_total}

    # compute average correlation per cluster (by video)
    cluster_to_correlations = {0: [], 1: []}
    for vid, cluster in video_labels.items():
        corr = video_correlation.get(vid, 0.0)
        cluster_to_correlations[cluster].append(corr)

    avg_corr_cluster_0 = float(np.mean(cluster_to_correlations[0])) if len(cluster_to_correlations[0]) > 0 else 0.0
    avg_corr_cluster_1 = float(np.mean(cluster_to_correlations[1])) if len(cluster_to_correlations[1]) > 0 else 0.0

    # decide which cluster corresponds to FAKE (lower temporal correlation likely fake)
    # depending on dataset, you might prefer higher/lower; here we assume cluster with lower avg corr -> FAKE
    if avg_corr_cluster_0 < avg_corr_cluster_1:
        fake_label = 0
        real_label = 1
    else:
        fake_label = 1
        real_label = 0

    # map video_labels to textual labels
    video_pred_text = {}
    for vid, cl in video_labels.items():
        video_pred_text[vid] = "FAKE" if cl == fake_label else "REAL"

    print(video_pred_text )
    # plot t-SNE colored by cluster (map cluster->text label in legend)
    cluster_to_name = {real_label: "REAL", fake_label: "FAKE"}
    plt.figure(figsize=(10, 8))
    for cluster_id in [0, 1]:
        mask = (labels == cluster_id)
        if reduced_features.shape[0] == 0:
            continue
        label_name = cluster_to_name.get(cluster_id, f"cluster_{cluster_id}")
        plt.scatter(reduced_features[mask, 0], reduced_features[mask, 1], label=label_name, alpha=0.6)
    plt.title('t-SNE Visualization of Video/Frame Features', fontsize=14)
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(alpha=0.5)
    plt.tight_layout()
    plt.savefig('tsne_visualization_testing.png')
    plt.show()

    json_data = [{"video_name": key, "pred_label": value} for key, value in video_pred_text.items()]

    with open(args.output_json, 'w') as json_file:
        json.dump(json_data, json_file, indent=2)

    print("Saved predictions to", args.output_json)

if __name__ == '__main__':
    main()
