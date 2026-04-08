import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from train_lama import SimpleInpaintingModel
import os

def load_model(model_path='best_lama_model.pth', device='cuda'):
    """Load the trained model"""
    model = SimpleInpaintingModel().to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model from {model_path}")
    else:
        print(f"Model not found at {model_path}, using untrained model")
    model.eval()
    return model

def process_image(model, damaged_img, mask_img, device='cuda'):
    """Process a single image through the model"""
    h, w = damaged_img.shape[:2]
    
    # Resize to model input size
    damaged_resized = cv2.resize(damaged_img, (256, 256))
    mask_resized = cv2.resize(mask_img, (256, 256))
    
    # Convert to tensors
    damaged_tensor = torch.from_numpy(damaged_resized).permute(2, 0, 1).float() / 255.0
    mask_tensor = torch.from_numpy(mask_resized).unsqueeze(0).float() / 255.0
    
    # Add batch dimension
    damaged_tensor = damaged_tensor.unsqueeze(0).to(device)
    mask_tensor = mask_tensor.unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        output = model(damaged_tensor, mask_tensor)
    
    # Convert back to image
    output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
    output = (output * 255).astype(np.uint8)
    
    # Resize back to original size
    output = cv2.resize(output, (w, h))
    
    return output

def visualize_comparison(clean_path, damaged_path, mask_path, model, device='cuda', save_path=None):
    """Create side-by-side comparison of clean, damaged, mask, and restored images"""
    
    # Load images
    clean = cv2.imread(clean_path)
    damaged = cv2.imread(damaged_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    # Convert BGR to RGB for display
    clean_rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    damaged_rgb = cv2.cvtColor(damaged, cv2.COLOR_BGR2RGB)
    
    # Get restored image
    restored = process_image(model, damaged, mask, device)
    restored_rgb = cv2.cvtColor(restored, cv2.COLOR_BGR2RGB)
    
    # Create visualization
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    axes[0].imshow(clean_rgb)
    axes[0].set_title('Original Clean', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(damaged_rgb)
    axes[1].set_title('Damaged (Input)', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    axes[2].imshow(mask, cmap='gray')
    axes[2].set_title('Mask', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    axes[3].imshow(restored_rgb)
    axes[3].set_title('Restored (Output)', fontsize=14, fontweight='bold')
    axes[3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    plt.show()
    
    return restored

def batch_visualize(num_samples=5, dataset='val', model_path='best_lama_model.pth'):
    """Visualize multiple samples"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = load_model(model_path, device)
    
    # Setup paths
    clean_dir = Path(f'data/{dataset}_small_masks/clean')
    damaged_dir = Path(f'data/{dataset}_small_masks/damaged')
    mask_dir = Path(f'data/{dataset}_small_masks/masks')
    
    # Get image files
    image_files = sorted(list(clean_dir.glob('*.jpg')) + list(clean_dir.glob('*.png')))
    
    if len(image_files) == 0:
        print(f"No images found in {clean_dir}")
        return
    
    # Create output directory
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    
    print(f"\nProcessing {num_samples} samples from {dataset} set...")
    
    # Process samples
    for i in range(min(num_samples, len(image_files))):
        filename = image_files[i].name
        
        clean_path = str(clean_dir / filename)
        damaged_path = str(damaged_dir / filename)
        mask_path = str(mask_dir / filename)
        
        save_path = str(output_dir / f'comparison_{i+1}.png')
        
        print(f"\n[{i+1}/{num_samples}] Processing {filename}...")
        
        restored = visualize_comparison(
            clean_path, 
            damaged_path, 
            mask_path, 
            model, 
            device, 
            save_path
        )
        
        # Also save individual restored image
        restored_save_path = str(output_dir / f'restored_{i+1}.jpg')
        cv2.imwrite(restored_save_path, restored)
        print(f"Saved restored image to {restored_save_path}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize LaMa model results')
    parser.add_argument('--num_samples', type=int, default=5, help='Number of samples to visualize')
    parser.add_argument('--dataset', type=str, default='val', choices=['train', 'val'], help='Dataset to use')
    parser.add_argument('--model', type=str, default='best_lama_model.pth', help='Path to model weights')
    
    args = parser.parse_args()
    
    batch_visualize(
        num_samples=args.num_samples,
        dataset=args.dataset,
        model_path=args.model
    )
    
    print("\n✓ Done! Check the 'results' folder for output images.")
