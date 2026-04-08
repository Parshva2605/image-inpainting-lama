# Complete Usage Guide

## Table of Contents
1. [Installation](#installation)
2. [Training](#training)
3. [Fine-tuning](#fine-tuning)
4. [Inference](#inference)
5. [Model Analysis](#model-analysis)
6. [Troubleshooting](#troubleshooting)

---

## Installation

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/image-inpainting-lama.git
cd image-inpainting-lama
```

### 2. Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify Installation
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
```

---

## Training

### Prepare Dataset

Your dataset should have this structure:
```
data/
├── train/              # Clean images
├── train_damaged/      # Damaged images
├── train_masks/        # Binary masks
├── val/               # Validation clean images
├── val_damaged/       # Validation damaged images
└── val_masks/         # Validation masks
```

### Train from Scratch

```bash
python train_lama.py
```

**Training Parameters:**
- Image size: 256×256
- Batch size: 8
- Epochs: 50
- Learning rate: 0.001
- Optimizer: Adam
- Loss: L1 Loss

**Expected Output:**
```
Training samples: 2708
Validation samples: 677
Epoch [1/50] Train Loss: 0.0922 Val Loss: 0.1317
Epoch [2/50] Train Loss: 0.0810 Val Loss: 0.1055
...
✓ Saved best model with val loss: 0.0639
```

**Training Time:**
- GPU (CUDA): ~2-3 hours
- CPU: ~10-15 hours

---

## Fine-tuning

### When to Fine-tune
- You have a pretrained model
- You want to adapt to new data
- You want to improve specific aspects

### Run Fine-tuning

```bash
python finetune_lama.py
```

**Fine-tuning Parameters:**
- Epochs: 20 (fewer than training)
- Learning rate: 0.0001 (10x lower)
- Includes learning rate scheduler
- Option to freeze encoder

### Advanced Fine-tuning

Edit `finetune_lama.py` to customize:

```python
finetune_lama(
    checkpoint_path='best_lama_model.pth',
    num_epochs=20,
    initial_lr=0.0001,
    freeze_encoder=False  # Set True to only train decoder
)
```

**Freeze Encoder Benefits:**
- Faster training
- Less risk of overfitting
- Good for small datasets

---

## Inference

### Single Image Restoration

```bash
python test_single_image.py
```

### Custom Inference Script

```python
import torch
import cv2
import numpy as np
from train_lama import SimpleInpaintingModel

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SimpleInpaintingModel().to(device)
model.load_state_dict(torch.load('best_lama_model.pth', map_location=device))
model.eval()

# Load images
damaged = cv2.imread('damaged_image.jpg')
mask = cv2.imread('mask.jpg', cv2.IMREAD_GRAYSCALE)

# Resize to 256x256
damaged = cv2.resize(damaged, (256, 256))
mask = cv2.resize(mask, (256, 256))

# Convert to tensors
damaged_tensor = torch.from_numpy(damaged).permute(2, 0, 1).float() / 255.0
mask_tensor = torch.from_numpy(mask).unsqueeze(0).float() / 255.0

# Add batch dimension
damaged_tensor = damaged_tensor.unsqueeze(0).to(device)
mask_tensor = mask_tensor.unsqueeze(0).to(device)

# Run inference
with torch.no_grad():
    output = model(damaged_tensor, mask_tensor)

# Convert back to image
output_img = output[0].cpu().permute(1, 2, 0).numpy() * 255
output_img = output_img.astype(np.uint8)

# Save result
cv2.imwrite('restored.jpg', output_img)
print("✓ Restored image saved as 'restored.jpg'")
```

### Batch Processing

```python
import os
from pathlib import Path

# Process all images in a folder
input_folder = 'damaged_images/'
mask_folder = 'masks/'
output_folder = 'restored_images/'

os.makedirs(output_folder, exist_ok=True)

for img_file in Path(input_folder).glob('*.jpg'):
    damaged = cv2.imread(str(img_file))
    mask = cv2.imread(str(mask_folder / img_file.name), cv2.IMREAD_GRAYSCALE)
    
    # Process (use code from above)
    # ...
    
    cv2.imwrite(str(Path(output_folder) / img_file.name), output_img)
    print(f"✓ Processed {img_file.name}")
```

---

## Model Analysis

### Analyze Model Architecture

```bash
python analyze_model_features.py
```

**Output:**
- Total parameters: 1,703,619
- Model size: 6.50 MB
- Layer-by-layer feature dimensions
- Encoder/Decoder parameter breakdown

### Analyze Training Results

```bash
python analyze_training.py
```

**Output:**
- Training vs validation loss curves
- Overfitting analysis
- Best model performance
- Training quality assessment

### Visualize Results

```bash
python visualize_results.py
```

Creates comparison images showing:
- Original damaged image
- Mask
- Restored image
- Ground truth (if available)

---

## Troubleshooting

### CUDA Out of Memory

**Solution 1: Reduce batch size**
```python
# In train_lama.py or finetune_lama.py
train_loader = DataLoader(train_dataset, batch_size=4, ...)  # Reduce from 8 to 4
```

**Solution 2: Use CPU**
```python
device = torch.device('cpu')
```

### Poor Restoration Quality

**Check 1: Mask quality**
- Masks should be binary (white = damaged, black = intact)
- Mask should align perfectly with damaged regions

**Check 2: Training data**
- Need sufficient training samples (>1000 recommended)
- Clean and damaged images must correspond

**Check 3: Model convergence**
```bash
python analyze_training.py
```
Check if validation loss is decreasing

### Import Errors

```bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt

# Check PyTorch installation
python -c "import torch; print(torch.__version__)"
```

### File Not Found Errors

**Check dataset structure:**
```bash
# Windows
dir data\train
dir data\train_damaged
dir data\train_masks

# Linux/Mac
ls data/train
ls data/train_damaged
ls data/train_masks
```

### Slow Training

**Use GPU:**
```python
# Check CUDA availability
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA device: {torch.cuda.get_device_name(0)}")
```

**Optimize data loading:**
```python
train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=4,  # Increase for faster data loading
    pin_memory=True  # If using CUDA
)
```

---

## Performance Tips

### 1. Use Mixed Precision Training
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for epoch in range(num_epochs):
    for damaged, mask, clean in train_loader:
        with autocast():
            output = model(damaged, mask)
            loss = criterion(output, clean)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
```

### 2. Data Augmentation
```python
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2)
])
```

### 3. Learning Rate Scheduling
```python
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5
)

# After each epoch
scheduler.step(val_loss)
```

---

## FAQ

**Q: How much data do I need?**
A: Minimum 500 images, recommended 2000+ for good results.

**Q: Can I use different image sizes?**
A: Yes, modify `img_size` parameter in dataset class. Model will resize automatically.

**Q: How long does training take?**
A: With GPU: 2-3 hours for 50 epochs. With CPU: 10-15 hours.

**Q: Can I resume training?**
A: Yes, use the fine-tuning script with your checkpoint.

**Q: What GPU do I need?**
A: Any CUDA-capable GPU with 4GB+ VRAM. GTX 1060 or better recommended.

---

## Additional Resources

- [PyTorch Documentation](https://pytorch.org/docs/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [Image Inpainting Papers](https://paperswithcode.com/task/image-inpainting)

---

## Support

For issues or questions:
1. Check this guide first
2. Review error messages carefully
3. Open an issue on GitHub
4. Provide error logs and system info
