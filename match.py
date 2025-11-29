import json

def compare_json_files(file1_path, file2_path, key_name="video_name", value1_name="pred_label", value2_name="label"):
    """
    Compare two JSON files and find entries with the same key and matching values.

    Parameters:
        file1_path (str): Path to the first JSON file (e.g., predictions.json).
        file2_path (str): Path to the second JSON file (e.g., truth.json).
        key_name (str): Key to match in both files (e.g., "video_name").
        value1_name (str): Value key in the first file (e.g., "pred_label").
        value2_name (str): Value key in the second file (e.g., "label").

    Returns:
        list: List of matching entries with their values from both files.
    """
    # Load JSON files
    with open(file1_path, 'r') as file1:
        data1 = json.load(file1)
    with open(file2_path, 'r') as file2:
        data2 = json.load(file2)

    # Create a dictionary from the second file for quick lookup
    data2_dict = {entry[key_name]: entry[value2_name] for entry in data2}

    # Compare and find matches
    matching_entries = []
    for entry in data1:
        video_name = entry[key_name]
        if video_name in data2_dict and entry[value1_name] == data2_dict[video_name]:
            matching_entries.append({
                key_name: video_name,
                value1_name: entry[value1_name],
                value2_name: data2_dict[video_name]
            })

    return matching_entries

# Example usage
file1_path = 'E:/Phase 1/3/Unsupervised_DF_Detection-main/DEMTEST.json'  # Path to predictions JSON
file2_path = 'E:/Phase 1/2/Unsupervised_DF_Detection-main/1video_labels.json'  # Path to truth JSON

matching_entries = compare_json_files(file1_path, file2_path)

# Output matching entries
output_path = 'matching_entries.json'
with open(output_path, 'w') as output_file:
    json.dump(matching_entries, output_file, indent=2)

print(f"Matching entries saved to: {output_path}")
