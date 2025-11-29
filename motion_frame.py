import cv2
import numpy as np
import os

# Set the path to the folder containing videos
video_folder_path = r"E:/Phase 1/2/dem/vid"
output_folder_path = r"E:/Phase 1/2/dem/motionframes1"

# Create output folder if it doesn't exist
os.makedirs(output_folder_path, exist_ok=True)

# Parameters for motion detection
motion_threshold = 0.3  # Adjust to control sensitivity

# Loop through all files in the video folder
for video_file in os.listdir(video_folder_path):
    video_path = os.path.join(video_folder_path, video_file)
    
    # Check if file is a video based on its extension (e.g., .mp4, .avi, .mkv)
    if not video_file.lower().endswith(('.mp4', '.avi', '.mkv')):
        continue

    # Set up video capture for each video file
    cap = cv2.VideoCapture(video_path)
    ret, prev_frame = cap.read()
    if not ret:
        print(f"Could not read {video_file}")
        continue

    # Convert first frame to grayscale
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    key_frames = []
    frame_count = 0
    key_frame_count = 0

    # Process each frame in the video
    while True:
        ret, curr_frame = cap.read()
        if not ret:
            break

        # Convert current frame to grayscale
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        # Calculate optical flow between current frame and previous frame
        flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 
                                            0.5, 3, 15, 3, 5, 1.2, 0)

        # Calculate magnitude of flow vectors
        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # Determine motion intensity
        mean_magnitude = np.mean(magnitude)

        # Select frame as key frame if motion exceeds threshold
        if mean_magnitude > motion_threshold:
            key_frame_count += 1
            key_frame_path = os.path.join(output_folder_path, f"{video_file}_frame{frame_count}.jpg")
            cv2.imwrite(key_frame_path, curr_frame)
            print(f"Saved key frame {key_frame_count} from {video_file} at frame {frame_count} ")

        # Update previous frame and increase frame count
        prev_gray = curr_gray
        frame_count += 1

    cap.release()

    print(f"Total key frames extracted from {video_file}: {key_frame_count}")

print("Key frame extraction completed for all videos.")
