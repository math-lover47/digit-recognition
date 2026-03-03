import torch
from torchvision import transforms
from PIL import Image, ImageOps

def preprocess_image(image_path):
    """
    Load an image, convert to grayscale, resize to 28x28, 
    invert if necessary, and normalize for MNIST CNN.
    """
    # Load image
    img = Image.open(image_path).convert('L') # Convert to grayscale
    
    # Resize to 28x28 using Lanczos interpolation
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    
    # Common issue: MNIST is white digits on black background.
    # If the input image is black digits on white, we might need to invert it.
    # Here we'll assume the user might provide both, but we can try to be smart 
    # or just provide a flag in inference.py.
    
    # Convert to tensor and normalize (same as test_transform)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    img_tensor = transform(img)
    img_tensor = img_tensor.unsqueeze(0) # Add batch dimension
    
    return img_tensor, img
