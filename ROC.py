import json
import matplotlib.pyplot as plt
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
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random Guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.show()

# Example Usage
file1 = 'E:/final/Unsupervised_DF_Detection-main/test100l100.json'  # File with predicted labels
file2 = 'E:/final/Unsupervised_DF_Detection-main/truth.json'  # File with ground truth labels

compare_and_evaluate(file1, file2)
