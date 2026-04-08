"""
Simple image enhancement without GFPGAN dependency issues
Uses basic CV techniques that work well
"""
import cv2
import numpy as np
import torch
from pathlib import Path
from train_lama import SimpleInpaintingModel
import matplotlib.pyplot as plt

def sharpen_image(img, strength=2.0):
    """Sharpen image using unsharp mask - STRONGER"""
    # Use smaller blur radius to preserve details
    gaussian = cv2.GaussianBlur(img, (0, 0), 1.0)
    sharpened = cv2.addWeighted(img, 1.0 + strength, gaussian, -strength, 0)
    # Clip values to valid range
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    return sharpened

def enhance_contrast(img, clip_limit=3.0):
    """Enhance contrast using CLAHE - STRONGER"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Stronger contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(4, 4))
    l = clahe.apply(l)
    
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    return enhanced

def detail_enhance(img):
    """Enhance fine details using edge-preserving filter"""
    # Use bilateral filter to reduce blur while keeping edges
    enhanced = cv2.bilateralFilter(img, 5, 50, 50)
    # Add back some sharpness
    kernel = np.array([[-1,-1,-1],
                       [-1, 9,-1],
                       [-1,-1,-1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    # Blend original and sharpened
    result = cv2.addWeighted(img, 0.5, sharpened, 0.5, 0)
    return result

def enhance_image(img, mode='sharp'):
    """
    Apply enhancement based on mode
    - 'sharp': Maximum sharpness, no blur
    - 'balanced': Moderate enhancement
    - 'detail': Edge-preserving enhancement
    """
    enhanced = img.copy()
    
    if mode == 'sharp':
        # Maximum sharpness, no denoising
        enhanced = enhance_contrast(enhanced, clip_limit=3.0)
        enhanced = sharpen_image(enhanced, strength=2.5)
        
    elif mode == 'balanced':
        # Balanced approach
        enhanced = enhance_contrast(enhanced, clip_limit=2.5)
        enhanced = sharpen_image(enhanced, strength=1.5)
        
    elif mode == 'detail':
        # Edge-preserving detail enhancement
        enhanced = detail_enhance(enhanced)
        enhanced = enhance_contrast(enhanced, clip_limit=2.0)
    
    return enhanced

def lama_restore_and_enhance(damaged_path, mask_path, output_path='enhanced_result.jpg',
                              model_path='best_lama_model.pth', mode='sharp'):
    """Two-stage: LaMa restoration + Simple enhancement"""
    
    print("\n" + "="*60)
    print(f"TWO-STAGE RESTORATION: LaMa + Enhancement (mode: {mode})")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Stage 1: LaMa restoration
    print("\n[Stage 1] LaMa Inpainting...")
    model = SimpleInpaintingModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    model.eval()
    
    damaged = cv2.imread(damaged_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    h, w = damaged.shape[:2]
    damaged_resized = cv2.resize(damaged, (256, 256))
    mask_resized = cv2.resize(mask, (256, 256))
    
    damaged_tensor = torch.from_numpy(damaged_resized).permute(2, 0, 1).float() / 255.0
    mask_tensor = torch.from_numpy(mask_resized).unsqueeze(0).float() / 255.0
    
    damaged_tensor = damaged_tensor.unsqueeze(0).to(device)
    mask_tensor = mask_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(damaged_tensor, mask_tensor)
    
    output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
    output = (output * 255).astype(np.uint8)
    restored = cv2.resize(output, (w, h))
    
    print("  ✓ LaMa restoration complete")
    
    # Stage 2: Enhancement
    print(f"\n[Stage 2] Enhancing quality (mode: {mode})...")
    enhanced = enhance_image(restored, mode=mode)
    print("  ✓ Enhancement complete")
    
    # Save results
    stage1_path = output_path.replace('.jpg', '_stage1_lama.jpg')
    cv2.imwrite(stage1_path, restored)
    cv2.imwrite(output_path, enhanced)
    
    print(f"\n✓ Stage 1 (LaMa only): {stage1_path}")
    print(f"✓ Stage 2 (Enhanced): {output_path}")
    print("="*60 + "\n")
    
    return restored, enhanced

def compare_enhancement(damaged_path, mask_path, clean_path=None, mode='sharp'):
    """Visual comparison of all stages"""
    
    restored, enhanced = lama_restore_and_enhance(damaged_path, mask_path, mode=mode)
    
    damaged = cv2.imread(damaged_path)
    
    # Convert BGR to RGB for display
    damaged_rgb = cv2.cvtColor(damaged, cv2.COLOR_BGR2RGB)
    restored_rgb = cv2.cvtColor(restored, cv2.COLOR_BGR2RGB)
    enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    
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
        axes[1, 0].set_title('Stage 1: LaMa Restored', fontsize=14, fontweight='bold')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(enhanced_rgb)
        axes[1, 1].set_title('Stage 2: Enhanced (Final)', fontsize=14, fontweight='bold')
        axes[1, 1].axis('off')
    else:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        axes[0].imshow(damaged_rgb)
        axes[0].set_title('Damaged Input', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        axes[1].imshow(restored_rgb)
        axes[1].set_title('Stage 1: LaMa Restored', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
        axes[2].imshow(enhanced_rgb)
        axes[2].set_title('Stage 2: Enhanced (Final)', fontsize=14, fontweight='bold')
        axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig('enhancement_comparison.png', dpi=150, bbox_inches='tight')
    print("✓ Saved comparison to 'enhancement_comparison.png'")
    plt.show()

def batch_enhance(num_samples=5):
    """Enhance multiple validation images"""
    
    clean_dir = Path('data/val_small_masks/clean')
    damaged_dir = Path('data/val_small_masks/damaged')
    mask_dir = Path('data/val_small_masks/masks')
    output_dir = Path('results_enhanced')
    
    output_dir.mkdir(exist_ok=True)
    
    image_files = sorted(list(clean_dir.glob('*.png')))[:num_samples]
    
    print(f"\nEnhancing {num_samples} validation images...\n")
    
    for idx, img_file in enumerate(image_files):
        filename = img_file.name
        print(f"[{idx+1}/{num_samples}] Processing {filename}...")
        
        damaged_path = str(damaged_dir / filename)
        mask_path = str(mask_dir / filename)
        output_path = str(output_dir / f'enhanced_{filename}')
        
        lama_restore_and_enhance(damaged_path, mask_path, output_path)
    
    print(f"\n✓ All images enhanced! Check '{output_dir}' folder")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhance images with LaMa + CV techniques')
    parser.add_argument('--damaged', type=str, default='data/val_small_masks/damaged/0801.png')
    parser.add_argument('--mask', type=str, default='data/val_small_masks/masks/0801.png')
    parser.add_argument('--clean', type=str, default='data/val_small_masks/clean/0801.png')
    parser.add_argument('--batch', type=int, default=0, help='Batch process N images')
    parser.add_argument('--mode', type=str, default='sharp', choices=['sharp', 'balanced', 'detail'],
                        help='Enhancement mode: sharp (no blur), balanced, or detail')
    
    args = parser.parse_args()
    
    if args.batch > 0:
        batch_enhance(args.batch)
    else:
        compare_enhancement(args.damaged, args.mask, args.clean, mode=args.mode)
