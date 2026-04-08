"""
Two-Stage Restoration: LaMa (inpainting) + Neuro-Deblur (remove blur)
"""
import sys
sys.path.insert(0, 'neuro-deblur')

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from train_lama import SimpleInpaintingModel

try:
    from neuro_deblur import DeblurModel
    DEBLUR_AVAILABLE = True
except ImportError:
    DEBLUR_AVAILABLE = False
    print("⚠ neuro-deblur not installed. Installing...")

def install_neuro_deblur():
    """Install neuro-deblur package"""
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-e", "neuro-deblur"], check=True)
    print("✓ neuro-deblur installed")

def lama_restore(damaged_path, mask_path, model_path='best_lama_model.pth'):
    """Stage 1: LaMa inpainting"""
    print("\n[Stage 1] LaMa Inpainting...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load LaMa model
    model = SimpleInpaintingModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    model.eval()
    
    # Load images
    damaged = cv2.imread(damaged_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    h, w = damaged.shape[:2]
    damaged_resized = cv2.resize(damaged, (256, 256))
    mask_resized = cv2.resize(mask, (256, 256))
    
    # Convert to tensors
    damaged_tensor = torch.from_numpy(damaged_resized).permute(2, 0, 1).float() / 255.0
    mask_tensor = torch.from_numpy(mask_resized).unsqueeze(0).float() / 255.0
    
    damaged_tensor = damaged_tensor.unsqueeze(0).to(device)
    mask_tensor = mask_tensor.unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        output = model(damaged_tensor, mask_tensor)
    
    # Convert back
    output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
    output = (output * 255).astype(np.uint8)
    restored = cv2.resize(output, (w, h))
    
    print("  ✓ LaMa restoration complete")
    return restored

def deblur_image(image_path, output_path, deblur_model):
    """Stage 2: Deblur using neuro-deblur"""
    print("\n[Stage 2] Deblurring with Neuro-Deblur...")
    
    # Deblur
    deblur_model.deblur_image(image_path, output_path)
    
    # Load result
    deblurred = cv2.imread(output_path)
    
    print("  ✓ Deblurring complete")
    return deblurred

def two_stage_restore(damaged_path, mask_path, output_path='final_deblurred.jpg'):
    """Complete pipeline: LaMa + Deblur"""
    
    print("="*60)
    print("TWO-STAGE RESTORATION: LaMa + Neuro-Deblur")
    print("="*60)
    
    # Import deblur model
    try:
        from neuro_deblur import DeblurModel
    except ImportError:
        print("\nInstalling neuro-deblur...")
        install_neuro_deblur()
        from neuro_deblur import DeblurModel
    
    # Initialize deblur model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nInitializing Neuro-Deblur model on {device}...")
    deblur_model = DeblurModel(device=device)
    print("✓ Deblur model loaded")
    
    # Stage 1: LaMa restoration
    restored = lama_restore(damaged_path, mask_path)
    
    # Save intermediate result
    stage1_path = output_path.replace('.jpg', '_stage1_lama.jpg')
    cv2.imwrite(stage1_path, restored)
    print(f"  ✓ Saved Stage 1: {stage1_path}")
    
    # Stage 2: Deblur
    deblurred = deblur_image(stage1_path, output_path, deblur_model)
    
    print(f"\n✓ Final output: {output_path}")
    print("="*60 + "\n")
    
    return restored, deblurred

def compare_results(damaged_path, mask_path, clean_path=None):
    """Visual comparison of all stages"""
    
    output_path = 'final_deblurred.jpg'
    restored, deblurred = two_stage_restore(damaged_path, mask_path, output_path)
    
    # Load images
    damaged = cv2.imread(damaged_path)
    
    # Convert BGR to RGB
    damaged_rgb = cv2.cvtColor(damaged, cv2.COLOR_BGR2RGB)
    restored_rgb = cv2.cvtColor(restored, cv2.COLOR_BGR2RGB)
    deblurred_rgb = cv2.cvtColor(deblurred, cv2.COLOR_BGR2RGB)
    
    if clean_path and Path(clean_path).exists():
        clean = cv2.imread(clean_path)
        clean_rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 14))
        
        axes[0, 0].imshow(clean_rgb)
        axes[0, 0].set_title('Original Clean', fontsize=14, fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(damaged_rgb)
        axes[0, 1].set_title('Damaged Input', fontsize=14, fontweight='bold')
        axes[0, 1].axis('off')
        
        axes[1, 0].imshow(restored_rgb)
        axes[1, 0].set_title('Stage 1: LaMa (Blurry)', fontsize=14, fontweight='bold')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(deblurred_rgb)
        axes[1, 1].set_title('Stage 2: Deblurred (Final)', fontsize=14, fontweight='bold', color='green')
        axes[1, 1].axis('off')
    else:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        axes[0].imshow(damaged_rgb)
        axes[0].set_title('Damaged Input', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        axes[1].imshow(restored_rgb)
        axes[1].set_title('Stage 1: LaMa (Blurry)', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
        axes[2].imshow(deblurred_rgb)
        axes[2].set_title('Stage 2: Deblurred ✓', fontsize=14, fontweight='bold', color='green')
        axes[2].axis('off')
    
    plt.suptitle('LaMa + Neuro-Deblur Pipeline', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig('lama_deblur_comparison.png', dpi=150, bbox_inches='tight')
    print("✓ Saved comparison: lama_deblur_comparison.png")
    plt.show()

def batch_process(num_samples=5):
    """Process multiple validation images"""
    
    from neuro_deblur import DeblurModel
    
    clean_dir = Path('data/val_small_masks/clean')
    damaged_dir = Path('data/val_small_masks/damaged')
    mask_dir = Path('data/val_small_masks/masks')
    output_dir = Path('results_deblurred')
    
    output_dir.mkdir(exist_ok=True)
    
    image_files = sorted(list(clean_dir.glob('*.png')))[:num_samples]
    
    print(f"\nProcessing {num_samples} images with LaMa + Deblur...\n")
    
    # Initialize deblur model once
    device = "cuda" if torch.cuda.is_available() else "cpu"
    deblur_model = DeblurModel(device=device)
    
    for idx, img_file in enumerate(image_files):
        filename = img_file.name
        print(f"\n[{idx+1}/{num_samples}] Processing {filename}...")
        
        damaged_path = str(damaged_dir / filename)
        mask_path = str(mask_dir / filename)
        output_path = str(output_dir / f'deblurred_{filename}')
        
        # Stage 1: LaMa
        restored = lama_restore(damaged_path, mask_path)
        stage1_path = str(output_dir / f'stage1_{filename}')
        cv2.imwrite(stage1_path, restored)
        
        # Stage 2: Deblur
        deblur_model.deblur_image(stage1_path, output_path)
        
        print(f"  ✓ Saved: {output_path}")
    
    print(f"\n✓ All images processed! Check '{output_dir}' folder")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='LaMa + Neuro-Deblur restoration')
    parser.add_argument('--damaged', type=str, default='data/val_small_masks/damaged/0801.png')
    parser.add_argument('--mask', type=str, default='data/val_small_masks/masks/0801.png')
    parser.add_argument('--clean', type=str, default='data/val_small_masks/clean/0801.png')
    parser.add_argument('--batch', type=int, default=0, help='Batch process N images')
    
    args = parser.parse_args()
    
    if args.batch > 0:
        batch_process(args.batch)
    else:
        compare_results(args.damaged, args.mask, args.clean)
