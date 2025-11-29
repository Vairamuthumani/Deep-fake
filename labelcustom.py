import os
import json

def create_image_labels_json(real_folder, fake_folder, output_json):
    # Dictionary to hold image names and labels
    image_labels = {}

    # Process real images folder
    for filename in os.listdir(real_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):  # Check for common image formats
            image_labels[filename] = 1  

    # Process fake images folder
    for filename in os.listdir(fake_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            image_labels[filename] = 0  

    # Write the dictionary to a JSON file
    with open(output_json, 'w') as json_file:
        json.dump(image_labels, json_file, indent=4)

    print(f"JSON file '{output_json}' created successfully with labels for real and fake images.")

# Example usage:
real_folder = r'I:\final\real frames'  # Replace with the path to the real images folder
fake_folder = r'I:\final\fake frames'  # Replace with the path to the fake images folder
output_json = r'I:\final\image_labels.json'    # Name of the output JSON file

create_image_labels_json(real_folder, fake_folder, output_json)
