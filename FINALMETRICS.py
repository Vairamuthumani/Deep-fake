# -*- coding: utf-8 -*-
"""
Created on Wed Nov 27 19:03:08 2024

@author: Team1
"""

import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_curve
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import LabelBinarizer

def compare_and_evaluate(file1, file2):
    # Load JSON files
    with open(file1, 'r') as f1:
        predictions = json.load(f1)
    with open(file2, 'r') as f2:
        truth = json.load(f2)

    # Create a dictionary from the truth file for quick lookup
    truth_dict = {entry["video_name"]: entry["label"] for entry in truth}

    # Extract ground truth and predicted labels for matching video names
    y_true = []
    y_pred = []
    y_pred_prob = []

    for pred in predictions:
        video_name = pred["video_name"]
        if video_name in truth_dict:
            y_true.append(truth_dict[video_name])  # Ground truth label
            y_pred.append(pred["pred_label"])     # Predicted label

    # Binarize the labels for precision-recall calculation (REAL = 0, FAKE = 1)
    lb = LabelBinarizer()
    y_true_bin = lb.fit_transform(y_true)
    y_pred_bin = lb.transform(y_pred)

    # Calculate accuracy metrics
    if not y_true:
        print("No matching video names found.")
        return

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=["REAL", "FAKE"])

    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=["REAL", "FAKE"]))
    print("\nAccuracy:", accuracy_score(y_true, y_pred))

    # Plot the confusion matrix
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"])
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.title("Confusion Matrix")
    plt.show()

    # Calculate precision-recall curve and plot at various thresholds
    precision, recall, thresholds = precision_recall_curve(y_true_bin, y_pred_bin)

    # Plot Precision-Recall curve
    plt.figure(figsize=(6, 4))
    plt.plot(recall, precision, marker='.', color='b')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')



    plt.grid(True)
    plt.show()
    # Extract ground truth and predicted labels for matching video names
    y_true = []
    y_pred = []
    y_pred_prob = []  # Placeholder for predicted probabilities

    for pred in predictions:
        video_name = pred["video_name"]
        if video_name in truth_dict:
            # Ground truth label
            y_true.append(truth_dict[video_name])
            # Predicted label
            y_pred.append(pred["pred_label"])
            # Assign a placeholder for predicted probabilities (if model gives this)
            if pred["pred_label"] == "REAL":
                y_pred_prob.append(0.8)  # Example: FAKE is more likely, so assign a higher probability
            else:
                y_pred_prob.append(0.2)  # Example: REAL is less likely, so assign a lower probability

    # Binarize the labels for ROC calculation (REAL = 0, FAKE = 1)
    lb = LabelBinarizer()
    y_true_bin = lb.fit_transform(y_true)
    y_pred_bin = lb.transform(y_pred)

    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_true_bin, y_pred_prob)
    roc_auc = auc(fpr, tpr)

    # Print AUROC
    print(f"Area Under the ROC Curve (AUROC): {roc_auc:.2f}")

    # Plot ROC curve
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, color='blue', label=f'ROC curve (AUROC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.show()
# Example Usage
file1 = 'E:/Phase 1/3/Unsupervised_DF_Detection-main/50.json'  # File 1 with predicted labels
file2 = 'E:/Phase 1/2/Unsupervised_DF_Detection-main/1video_labels.json'  # File 2 with ground truth labels

compare_and_evaluate(file1, file2)
