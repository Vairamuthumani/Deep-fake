import tensorflow as tf
import numpy as np
import os
import json
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from PIL import Image  # Import PIL for saving images

# Function to load and preprocess the image (resize to 720x1280 for simplicity)
def preprocess_image(image_path, target_size=(720, 1280)):
    img = load_img(image_path, target_size=target_size)  # Load image and resize
    img_array = img_to_array(img)  # Convert to array
    img_array = img_array / 255.0  # Normalize the values
    return img_array

# Function to load labels from a JSON file
def load_labels_from_json(json_file):
    with open(json_file, 'r') as f:
        labels = json.load(f)
    return labels

# Function to load all images from the folder and match them with the labels
def load_images_from_folder(image_folder, labels):
    x_data = []
    y_data = []
    
    for image_name, label in labels.items():
        image_path = os.path.join(image_folder, image_name)
        if os.path.exists(image_path):
            x_data.append(preprocess_image(image_path))
            y_data.append([1, 0] if label == "0" else [0, 1])  # Assuming binary classification: "0" -> real, "1" -> fake
        else:
            print(f"Warning: Image {image_name} not found in the folder.")
    
    return np.array(x_data), np.array(y_data)

# Function to save the enhanced image to a custom folder
def save_enhanced_image(image_array, save_path):
    # Convert the enhanced image back to [0, 255] range for saving
    image_array = np.clip(image_array * 255.0, 0, 255).astype(np.uint8)  # Rescale back to [0, 255] and convert to uint8
    image_pil = Image.fromarray(image_array)  # Convert to PIL Image
    image_pil.save(save_path)  # Save the image

# Define the path to the image folder and JSON file
image_folder = r'E:/vid/all'
json_file = r'E:/image_labels.json'

# Directory to save enhanced images
save_folder =  r'E:/vid/all_enhanced'

# Create the folder if it doesn't exist
if not os.path.exists(save_folder):
    os.makedirs(save_folder)

# Load labels from JSON
labels = load_labels_from_json(json_file)

# Load images and their corresponding labels
x_data, y_data = load_images_from_folder(image_folder, labels)

# Create the dataset D
D = list(zip(x_data, y_data))

# Initial Visibility Matrix v (720x1280)
v = np.ones_like(x_data[0])

# Define a simple model for demonstration (fθ)
def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(720, 1280, 3)),  # Input shape is now (720, 1280, 3) for RGB images
        tf.keras.layers.Dense(2, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy')
    return model

# Initialize the model
model = build_model()

# Function to train the model on dataset D
def train_model(D, model, epochs=5):
    for epoch in range(epochs):
        total_loss = 0
        for x, y in D:
            x = np.expand_dims(x, axis=0)  # Add batch dimension
            y = np.expand_dims(y, axis=0)  # Add batch dimension
            
            # Train on batch
            loss = model.train_on_batch(x, y)
            total_loss += loss
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(D):.4f}')

# Function to update the visibility matrix v
def update_visibility_matrix(v, D, model):
    v_new = np.copy(v)  # Copy the current visibility matrix
    for x, y in D:
        x = np.expand_dims(x, axis=0)  # Add batch dimension
        y_pred = model.predict(x, verbose=0)[0]  # Predict on x

        true_class = np.argmax(y)
        p = y_pred[true_class]

        # Update v based on loss for the true class
        for i in range(x.shape[1]):
            for j in range(x.shape[2]):
                # Max(0, 1 - predicted_score * true_label)
                loss_v = max(0, 1 - p * y[true_class])
                v_new[i, j] -= 0.01 * loss_v  # Adjust v using a small learning rate (0.01)

    return np.clip(v_new, 0.5, 1.5)  # Ensure v stays in a reasonable range

# Function to create a new dataset Dev with enhanced visibility and save images
def create_dev(D, v):
    Dev = []
    for idx, (x, y) in enumerate(D):
        v_x = v * x  # Element-wise multiplication
        Dev.append((v_x, y))

        # Save the enhanced image after applying visibility matrix
        enhanced_image_path = os.path.join(save_folder, f"enhanced_image_{idx}.png")  # Save in the custom folder
        save_enhanced_image(v_x, enhanced_image_path)  # Save the enhanced image

    return Dev

# Initial Training on Dataset D
print("Initial Training on Dataset D:")
train_model(D, model, epochs=5)

# Update the visibility matrix after the first iteration
print("\nUpdating visibility matrix after iteration 1:")
v = update_visibility_matrix(v, D, model)
print(f"Updated Visibility Matrix v:\n{v}")

# Create new dataset Dev with enhanced visibility and save images
Dev = create_dev(D, v)

# Retrain the model on the new dataset Dev
print("\nRetraining on Dataset Dev:")
train_model(Dev, model, epochs=5)

# Update the visibility matrix again (second iteration)
print("\nUpdating visibility matrix after iteration 2:")
v = update_visibility_matrix(v, D, model)
print(f"Updated Visibility Matrix v:\n{v}")

# Create new dataset Dev after second iteration and save images
Dev = create_dev(D, v)

# Retrain the model on the new dataset Dev
print("\nRetraining on Dataset Dev after second iteration:")
train_model(Dev, model, epochs=5)

