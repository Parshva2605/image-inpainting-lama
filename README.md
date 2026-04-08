# Image Inpainting with LaMa Model

A deep learning project for image restoration and inpainting using a U-Net based architecture inspired by LaMa (Large Mask Inpainting). This model can restore damaged or masked regions in images.

## 🎯 Project Overview

This project implements an image inpainting model that can:
- Remove unwanted objects from images
- Restore damaged or corrupted image regions
- Fill in masked areas with realistic content
- Handle various mask sizes and shapes

## 🏗️ Model Architecture

- **Type**: U-Net based encoder-decoder architecture
- **Parameters**: 1,703,619 (~1.7M)
- **Model Size**: 6.50 MB
- **Input**: 256×256 RGB images + binary masks
- **Output**: 256×256 restored RGB images

### Feature Extraction Layers:
- **Encoder 1**: 64 feature channels (edges, textures)
- **Encoder 2**: 128 feature channels (shapes, patterns)
- **Encoder 3**: 256 feature channels (semantic features)
- **Total**: 448 feature maps at different scales

## 📋 Requirements

```bash
pip install -r requirements.txt
```

### Main Dependencies:
- Python 3.8+
- PyTorch 1.10+
- OpenCV
- NumPy
- Matplotlib

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/image-inpainting-lama.git
cd image-inpainting-lama
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download Pretrained Model

The trained model `best_lama_model.pth` is included in the repository (6.50 MB).

### 4. Run Inference

```bash
python inference.py --input path/to/damaged/image.jpg --mask path/to/mask.jpg --output restored.jpg
```

## 📁 Project Structure

```
image-inpainting-lama/
├── best_lama_model.pth          # Trained model weights
├── train_lama.py                # Training script
├── finetune_lama.py            # Fine-tuning script
├── inference.py                 # Inference script
├── test_single_image.py        # Single image testing
├── analyze_model_features.py   # Model analysis
├── analyze_training.py         # Training analysis
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── data/                       # Dataset directory
│   ├── train/                  # Clean training images
│   ├── train_damaged/          # Damaged training images
│   └── train_masks/            # Training masks
└── results/                    # Output results
```

## 🎓 Training

### Train from Scratch

```bash
python train_lama.py
```

Training parameters:
- Epochs: 50
- Batch size: 8
- Learning rate: 0.001
- Loss function: L1 Loss
- Optimizer: Adam

### Fine-tune Existing Model

```bash
python finetune_lama.py
```

Fine-tuning parameters:
- Epochs: 20
- Learning rate: 0.0001 (10x lower)
- Includes learning rate scheduler
- Option to freeze encoder layers

## 📊 Model Performance

- **Training Loss**: 0.0406
- **Validation Loss**: 0.0662
- **Best Validation Loss**: 0.0639 (Epoch 48)
- **Training Quality**: Excellent (no overfitting)

## 🔧 Usage Examples

### Basic Inference

```python
import torch
import cv2
from train_lama import SimpleInpaintingModel

# Load model
model = SimpleInpaintingModel()
model.load_state_dict(torch.load('best_lama_model.pth'))
model.eval()

# Load and preprocess images
damaged = cv2.imread('damaged.jpg')
mask = cv2.imread('mask.jpg', cv2.IMREAD_GRAYSCALE)

# Run inference
with torch.no_grad():
    output = model(damaged_tensor, mask_tensor)

# Save result
cv2.imwrite('restored.jpg', output)
```

### Analyze Model Features

```bash
python analyze_model_features.py
```

This will show:
- Total parameters and model size
- Layer-by-layer feature dimensions
- Feature extraction summary

## 📈 Training Results

The model was trained for 50 epochs with the following results:

| Metric | Value |
|--------|-------|
| Final Train Loss | 0.0406 |
| Final Val Loss | 0.0662 |
| Best Val Loss | 0.0639 |
| Model Parameters | 1.7M |
| Training Time | ~50 epochs |

## 🎨 Dataset

The model expects:
- **Clean images**: Original undamaged images
- **Damaged images**: Images with regions to be restored
- **Masks**: Binary masks indicating damaged regions (white = damaged, black = intact)

Dataset structure:
```
data/
├── train/              # Clean training images
├── train_damaged/      # Damaged training images
├── train_masks/        # Training masks
├── val/               # Validation clean images
├── val_damaged/       # Validation damaged images
└── val_masks/         # Validation masks
```

## 🛠️ Advanced Features

### Fine-tuning Options

```python
finetune_lama(
    checkpoint_path='best_lama_model.pth',
    num_epochs=20,
    initial_lr=0.0001,
    freeze_encoder=False  # Set True to only train decoder
)
```

### Custom Training

Modify `train_lama.py` to adjust:
- Image size (default: 256×256)
- Batch size
- Learning rate
- Number of epochs
- Loss function

## 📝 Citation

If you use this project in your research, please cite:

```bibtex
@misc{image-inpainting-lama,
  title={Image Inpainting with LaMa-inspired Architecture},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/image-inpainting-lama}
}
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Inspired by LaMa (Large Mask Inpainting) architecture
- Built with PyTorch
- Dataset preprocessing with OpenCV

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact [your-email@example.com]

## 🔗 Links

- [Project Repository](https://github.com/yourusername/image-inpainting-lama)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [OpenCV Documentation](https://docs.opencv.org/)
