"""
Compare model performance across different validation samples
to see if training is actually improving
"""
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from train_lama import SimpleInpaintingModel

def test_on_multiple_images(model_path='best_lama_model.pth', num_samples=6):
    """Test current model on multiple validation images"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = SimpleInpaintingModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    model.eval()
    
    # Get validation images
    clean_dir = Path('data/val_small_masks/clean')
    damaged_dir = Path('data/val_small_masks/damaged')
    mask_dir = Path('data/val_small_masks/masks')
    
    image_files = sorted(list(clean_dir.glob('*.png')))[:num_samples]
    
    # Create figure
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, num_samples * 4))
    
    total_loss = 0
    
    for idx, img_file in enumerate(image_files):
        filename = img_file.name
        
        # Load images
        clean = cv2.imread(str(clean_dir / filename))
        damaged = cv2.imread(str(damaged_dir / filename))
        mask = cv2.imread(str(mask_dir / filename), cv2.IMREAD_GRAYSCALE)
        
        # Process
        h, w = damaged.shape[:2]
        damaged_resized = cv2.resize(damaged, (256, 256))
        mask_resized = cv2.resize(mask, (256, 256))
        
        damaged_tensor = torch.from_numpy(damaged_resized).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask_resized).unsqueeze(0).float() / 255.0
        
        damaged_tensor = damaged_tensor.unsqueeze(0).to(device)
        mask_tensor = mask_tensor.unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            output = model(damaged_tensor, mask_tensor)
        
        # Calculate loss
        clean_tensor = torch.from_numpy(cv2.resize(clean, (256, 256))).permute(2, 0, 1).float() / 255.0
        clean_tensor = clean_tensor.unsqueeze(0).to(device)
        loss = torch.nn.L1Loss()(output, clean_tensor).item()
        total_loss += loss
        
        # Convert back
        output_img = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
        output_img = (output_img * 255).astype(np.uint8)
        output_img = cv2.resize(output_img, (w, h))
        
        # Convert BGR to RGB
        clean_rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
        damaged_rgb = cv2.cvtColor(damaged, cv2.COLOR_BGR2RGB)
        output_rgb = cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)
        
        # Plot
        axes[idx, 0].imshow(clean_rgb)
        axes[idx, 0].set_title(f'Clean - {filename}', fontsize=10)
        axes[idx, 0].axis('off')
        
        axes[idx, 1].imshow(damaged_rgb)
        axes[idx, 1].set_title('Damaged', fontsize=10)
        axes[idx, 1].axis('off')
        
        axes[idx, 2].imshow(mask, cmap='gray')
        axes[idx, 2].set_title('Mask', fontsize=10)
        axes[idx, 2].axis('off')
        
        axes[idx, 3].imshow(output_rgb)
        axes[idx, 3].set_title(f'Restored (Loss: {loss:.4f})', fontsize=10)
        axes[idx, 3].axis('off')
    
    avg_loss = total_loss / num_samples
    
    plt.suptitle(f'Model Performance - Average Loss: {avg_loss:.4f}', 
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig('model_performance_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved comparison to 'model_performance_comparison.png'")
    print(f"✓ Average Loss across {num_samples} images: {avg_loss:.4f}")
    plt.show()
    
    return avg_loss

def calculate_metrics(model_path='best_lama_model.pth'):
    """Calculate detailed metrics on validation set"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = SimpleInpaintingModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    model.eval()
    
    # Get all validation images
    clean_dir = Path('data/val_small_masks/clean')
    damaged_dir = Path('data/val_small_masks/damaged')
    mask_dir = Path('data/val_small_masks/masks')
    
    image_files = sorted(list(clean_dir.glob('*.png')))
    
    total_l1_loss = 0
    total_mse = 0
    
    print(f"\nCalculating metrics on {len(image_files)} validation images...")
    
    for img_file in image_files:
        filename = img_file.name
        
        # Load images
        clean = cv2.imread(str(clean_dir / filename))
        damaged = cv2.imread(str(damaged_dir / filename))
        mask = cv2.imread(str(mask_dir / filename), cv2.IMREAD_GRAYSCALE)
        
        # Process
        damaged_resized = cv2.resize(damaged, (256, 256))
        mask_resized = cv2.resize(mask, (256, 256))
        clean_resized = cv2.resize(clean, (256, 256))
        
        damaged_tensor = torch.from_numpy(damaged_resized).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask_resized).unsqueeze(0).float() / 255.0
        clean_tensor = torch.from_numpy(clean_resized).permute(2, 0, 1).float() / 255.0
        
        damaged_tensor = damaged_tensor.unsqueeze(0).to(device)
        mask_tensor = mask_tensor.unsqueeze(0).to(device)
        clean_tensor = clean_tensor.unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            output = model(damaged_tensor, mask_tensor)
        
        # Calculate metrics
        l1_loss = torch.nn.L1Loss()(output, clean_tensor).item()
        mse = torch.nn.MSELoss()(output, clean_tensor).item()
        
        total_l1_loss += l1_loss
        total_mse += mse
    
    avg_l1 = total_l1_loss / len(image_files)
    avg_mse = total_mse / len(image_files)
    psnr = 10 * np.log10(1.0 / avg_mse) if avg_mse > 0 else float('inf')
    
    print("\n" + "="*50)
    print("MODEL PERFORMANCE METRICS")
    print("="*50)
    print(f"Average L1 Loss:  {avg_l1:.4f}")
    print(f"Average MSE:      {avg_mse:.6f}")
    print(f"PSNR:             {psnr:.2f} dB")
    print("="*50)
    print("\nInterpretation:")
    print(f"  L1 Loss {avg_l1:.4f}: {'Excellent' if avg_l1 < 0.05 else 'Very Good' if avg_l1 < 0.08 else 'Good' if avg_l1 < 0.10 else 'Fair'}")
    print(f"  PSNR {psnr:.1f} dB: {'Excellent' if psnr > 30 else 'Very Good' if psnr > 25 else 'Good' if psnr > 20 else 'Fair'}")
    print("="*50 + "\n")
    
    return avg_l1, avg_mse, psnr

if __name__ == "__main__":
    print("Testing current best model on multiple validation images...\n")
    
    # Test on 6 different images
    avg_loss = test_on_multiple_images(num_samples=6)
    
    # Calculate detailed metrics
    calculate_metrics()
