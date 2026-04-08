import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from train_lama import SimpleInpaintingModel
import sys

def test_single_image(clean_path, damaged_path, mask_path, model_path='best_lama_model.pth'):
    """Test model on a single image and display results"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = SimpleInpaintingModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Loaded model from {model_path}")
    
    # Load images
    clean = cv2.imread(clean_path)
    damaged = cv2.imread(damaged_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    print(f"Image shape: {damaged.shape}")
    print(f"Mask shape: {mask.shape}")
    
    # Resize for model
    h, w = damaged.shape[:2]
    damaged_resized = cv2.resize(damaged, (256, 256))
    mask_resized = cv2.resize(mask, (256, 256))
    
    # Convert to tensors
    damaged_tensor = torch.from_numpy(damaged_resized).permute(2, 0, 1).float() / 255.0
    mask_tensor = torch.from_numpy(mask_resized).unsqueeze(0).float() / 255.0
    
    damaged_tensor = damaged_tensor.unsqueeze(0).to(device)
    mask_tensor = mask_tensor.unsqueeze(0).to(device)
    
    # Inference
    print("Running inference...")
    with torch.no_grad():
        output = model(damaged_tensor, mask_tensor)
    
    # Convert back
    output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
    output = (output * 255).astype(np.uint8)
    output = cv2.resize(output, (w, h))
    
    # Convert BGR to RGB for display
    clean_rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    damaged_rgb = cv2.cvtColor(damaged, cv2.COLOR_BGR2RGB)
    output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
    
    # Display
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    axes[0, 0].imshow(clean_rgb)
    axes[0, 0].set_title('Original Clean', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(damaged_rgb)
    axes[0, 1].set_title('Damaged (Input)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(mask, cmap='gray')
    axes[1, 0].set_title('Damage Mask', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(output_rgb)
    axes[1, 1].set_title('Restored (Output)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('single_test_result.png', dpi=150, bbox_inches='tight')
    print("Saved result to 'single_test_result.png'")
    plt.show()
    
    # Save restored image
    cv2.imwrite('restored_output.jpg', output)
    print("Saved restored image to 'restored_output.jpg'")

if __name__ == "__main__":
    # Default: test on first validation image
    clean_path = 'data/val_small_masks/clean/0801.png'
    damaged_path = 'data/val_small_masks/damaged/0801.png'
    mask_path = 'data/val_small_masks/masks/0801.png'
    
    if len(sys.argv) > 1:
        clean_path = sys.argv[1]
        damaged_path = sys.argv[2]
        mask_path = sys.argv[3]
    
    test_single_image(clean_path, damaged_path, mask_path)
