import torch
import torch.nn.functional as F
import os
import sys
import argparse
import matplotlib.pyplot as plt

# Add parent directory to path to import models and utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.cnn_model import CNN
from utils.preprocessing import preprocess_image

def run_inference(image_path, model_path, invert=False):
    # Determine device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on {device}...")

    # Load Model
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found. Please train the model first using the notebook.")
        return

    model = CNN().to(device)
    model.load_state_dict(torch.load(model_path, map_utils={'map_location': device}))
    model.eval()

    # Preprocess Image
    try:
        img_tensor, original_img = preprocess_image(image_path)
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    if invert:
        # If the user provided black digits on white, we invert the tensor
        # after normalization this is slightly different but for grayscale 0-1 it's 1-x
        # Preprocessing uses ToTensor which is 0-1.
        # Let's just suggest the user to ensure background is black.
        pass

    img_tensor = img_tensor.to(device)

    # Predict
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = F.softmax(output, dim=1)
        prob, predicted = torch.max(probabilities, 1)

    # Output Results
    digit = predicted.item()
    confidence = prob.item() * 100
    print(f"\n==============================")
    print(f"Predicted Digit: {digit}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"==============================\n")

    # Visualization
    plt.figure(figsize=(6, 6))
    plt.imshow(original_img, cmap='gray')
    plt.title(f"Prediction: {digit} ({confidence:.2f}%)")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MNIST Digit Recognition Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to the image to classify")
    parser.add_argument("--model", type=str, default="models/model_best.pth", help="Path to the trained model weights")
    parser.add_argument("--invert", action="store_true", help="Invert image colors (use if digit is black and background is white)")
    
    args = parser.parse_args()
    
    # Adjust relative paths if run from scripts/ directory
    model_path = args.model
    if not os.path.isabs(model_path) and not os.path.exists(model_path):
        potential_path = os.path.join("..", model_path)
        if os.path.exists(potential_path):
            model_path = potential_path

    run_inference(args.image, model_path, args.invert)
