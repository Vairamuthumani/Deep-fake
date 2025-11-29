import os
import json

def generate_video_labels(real_folder, fake_folder, output_json_path):
    # Initialize a list to store the results
    video_labels = []

    # Process the REAL videos
    for video_name in os.listdir(real_folder):
        video_path = os.path.join(real_folder, video_name)
        if os.path.isfile(video_path):
            # Remove the file extension from the video name
            video_name_without_extension = os.path.splitext(video_name)[0]
            # Append video name with the label "REAL"
            video_labels.append({"video_name": video_name_without_extension, "label": "REAL"})

    # Process the FAKE videos
    for video_name in os.listdir(fake_folder):
        video_path = os.path.join(fake_folder, video_name)
        if os.path.isfile(video_path):
            # Remove the file extension from the video name
            video_name_without_extension = os.path.splitext(video_name)[0]
            # Append video name with the label "FAKE"
            video_labels.append({"video_name": video_name_without_extension, "label": "FAKE"})

    # Save the results to a JSON file
    with open(output_json_path, 'w') as json_file:
        json.dump(video_labels, json_file, indent=2)

    print(f"JSON file generated at: {output_json_path}")

# Usage
real_folder = r'I:\final\real'  # Replace with the path to the REAL videos folder
fake_folder = r'I:\final\fake'  # Replace with the path to the FAKE videos folder
output_json_path = '1video_labels.json'  # Replace with the desired output JSON file path

# Generate the JSON file
generate_video_labels(real_folder, fake_folder, output_json_path)
