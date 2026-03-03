# MNIST Digit Recognition with PyTorch

This project implements a Convolutional Neural Network (CNN) to recognize handwritten digits from the MNIST dataset. It features a modular structure with an interactive training notebook and a standalone inference script.

## Project Structure

```
digit-recognition/
├── ai_explanations/    # Detailed AI/DL logic explanations (gitignored)
│   ├── model_architecture.md # Step-by-step model explanation
│   ├── training_pipeline.md  # Step-by-step notebook explanation
│   ├── advanced_training.md  # AdamW, Warmup, and Weight Decay
│   ├── model_components.md   # Loss, Activation, and Optimizers
│   └── training_loop_detail.md # [NEW] train_one_epoch deep dive
├── data/               # MNIST dataset storage
├── models/             # Shared model architectures
│   ├── cnn_model.py    # CNN definition
│   └── model_best.pth  # Trained model weights (after training)
├── notebooks/          # Interactive experiments
│   └── train.ipynb     # Data loading, EDA, Training, & Validation
├── scripts/            # Inference and testing
│   └── inference.py    # Model inference script
├── utils/              # Helper utilities
│   └── preprocessing.py # Image preprocessing for inference
├── requirements.txt    # Dependencies
└── README.md           # Instructions
```

## Features

- **Modular Design**: Separated model architecture, training logic, and inference scripts.
- **Interactive Training**: Detailed Jupyter Notebook for training with EDA visualizations and performance plots.
- **CNN Architecture**:
  - Conv(32) -> Conv(64) -> MaxPool -> Dropout
  - FC(128) -> Dropout -> FC(10)
- **Data Augmentation**: Random rotation, scaling, and shearing incorporated into the training pipeline.
- **CLI Inference**: Easily test the model on your own images or video frames.

## Getting Started

### 1. Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### 2. Training the Model

Open the `notebooks/train.ipynb` file in your favorite Jupyter environment (Jupyter Lab, VS Code, etc.) and run all cells. This script will:
- Download the MNIST dataset.
- Perform Exploratory Data Analysis.
- Train the CNN for 10 epochs.
- Save the best model weights to `models/model_best.pth`.

### 3. Inference

Once the model is trained, you can test it with your own images:

```bash
python scripts/inference.py --image path/to/your/digit_image.png
```

**Note**: Since MNIST consists of white digits on a black background, if your input image has black digits on a white background, use the `--invert` flag (or ensure the image is pre-processed to match the MNIST format).

## Hyperparameters

- **Batch Size**: 64
- **Epochs**: 10
- **Learning Rate**: 0.001 (Adam) with StepLR scheduler (gamma=0.7)
- **Loss**: CrossEntropyLoss
