import cv2
import os
import torch

def extract_frames(video_folder, output_folder, frame_rate=1):
    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Check if GPU is available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Iterate over all video files in the specified folder
    for filename in os.listdir(video_folder):
        if filename.endswith(('.mp4', '.avi', '.mov')):  # Add other video formats as needed
            video_path = os.path.join(video_folder, filename)
            cap = cv2.VideoCapture(video_path)

            if not cap.isOpened():
                print(f"Error opening video file {video_path}")
                continue

            frame_count = 0
            success, frame = cap.read()
            while success:
                # Save frame at the specified frame rate
                if frame_count % frame_rate == 0:
                    # Convert frame to a PyTorch tensor and move to GPU
                    frame_tensor = torch.from_numpy(frame).permute(2, 0, 1).float().to(device)
                    
                    # Here you can add any GPU-based processing if needed

                    # Save frame as an image
                    output_frame_path = os.path.join(output_folder, f"{os.path.splitext(filename)[0]}_frame{frame_count}.jpg")
                    cv2.imwrite(output_frame_path, frame)

                frame_count += 1
                success, frame = cap.read()

            cap.release()
            print(f"Extracted {frame_count} frames from {filename}")


if __name__ == "__main__":
    video_folder = r"I:\final\fake"  # Replace with your video folder path
    output_folder = r"I:\final\fake\fake frames"  # Replace with your desired output folder path
    frame_rate = 10  # Adjust to save every nth frame (e.g., every 30 frames)

    extract_frames(video_folder, output_folder, frame_rate)

