import cv2
import os
import torch

def load_and_resize_images(image_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)  # Create output directory if it doesn't exist
    images = []
    for filename in os.listdir(image_dir):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(image_dir, filename)
            img = cv2.imread(img_path)
            img = cv2.resize(img, (1280, 720))  # Resize to 256x256
            
            # Save the resized image
            resized_img_path = os.path.join(output_dir, filename)
            cv2.imwrite(resized_img_path, img)  # Save resized image
            
            img_tensor = torch.tensor(img / 255.0, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)  # CxHxW
            images.append(img_tensor)
    
    return torch.cat(images)

# Example usage
if __name__ == "__main__":
    image_directory = r"C:\Users\Team1\Documents\Phase 1\Dataset\Celeb-DF\test\frames"  # Path to your image dataset
    output_directory = r"C:\Users\Team1\Documents\Phase 1\Dataset\Celeb-DF\test\resized_images"  # Directory to save resized images
    images = load_and_resize_images(image_directory, output_directory)
    print(f"Loaded and resized {len(images)} images.")
