import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        # Conv Layer 1: 1 input channel (grayscale), 32 output channels, 3x3 kernel
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # Conv Layer 2: 32 input, 64 output channels, 3x3 kernel
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        
        # Pooling: MaxPool2D (2x2)
        self.pool = nn.MaxPool2d(2, 2)
        
        # Regularization: Dropout
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        
        # Fully Connected Layers
        # After two conv layers and one pool, 28x28 becomes 14x14
        # Since I use padding=1 in conv layers, size stays same before pooling
        # conv1 (28x28) -> conv2 (28x28) -> pool (14x14)
        self.fc1 = nn.Linear(64 * 14 * 14, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # Apply conv layers with ReLU activation
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        
        # Apply pooling and dropout
        x = self.pool(x)
        x = self.dropout1(x)
        
        # Flatten the feature map
        x = torch.flatten(x, 1)
        
        # FC Layer 1
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        
        # Output layer
        x = self.fc2(x)
        return x

if __name__ == "__main__":
    # Test the model with a dummy input
    model = CNN()
    dummy_input = torch.randn(1, 1, 28, 28)
    output = model(dummy_input)
    print(f"Model initialized. Output shape: {output.shape}")
