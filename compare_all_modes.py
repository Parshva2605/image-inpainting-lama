"""
Compare all enhancement modes to find the best one
"""
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from train_lama import SimpleInpaintingModel
from simple_enhancement import enhance_image

def restore_with_lama(damaged_path, mask_path, model_path='best_lama_model.pth'):
    """Get LaMa restoration"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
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
    
    return restored

def compare_all_modes(damaged_path, mask_path, clean_path=None):
    """Compare: Original | LaMa Only | Sharp | Balanced | Detail"""
    
    print("Comparing all enhancement modes...\n")
    
    # Get LaMa restoration
    print("[1/4] Running LaMa restoration...")
    restored = restore_with_lama(damaged_path, mask_path)
    
    # Apply different enhancement modes
    print("[2/4] Applying 'sharp' mode (no blur)...")
    enhanced_sharp = enhance_image(restored, mode='sharp')
    
    print("[3/4] Applying 'balanced' mode...")
    enhanced_balanced = enhance_image(restored, mode='balanced')
    
    print("[4/4] Applying 'detail' mode...")
    enhanced_detail = enhance_image(restored, mode='detail')
    
    # Load images
    damaged = cv2.imread(damaged_path)
    
    # Convert BGR to RGB
    damaged_rgb = cv2.cvtColor(damaged, cv2.COLOR_BGR2RGB)
    restored_rgb = cv2.cvtColor(restored, cv2.COLOR_BGR2RGB)
    sharp_rgb = cv2.cvtColor(enhanced_sharp, cv2.COLOR_BGR2RGB)
    balanced_rgb = cv2.cvtColor(enhanced_balanced, cv2.COLOR_BGR2RGB)
    detail_rgb = cv2.cvtColor(enhanced_detail, cv2.COLOR_BGR2RGB)
    
    # Create comparison
    if clean_path and Path(clean_path).exists():
        clean = cv2.imread(clean_path)
        clean_rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        axes[0, 0].imshow(clean_rgb)
        axes[0, 0].set_title('Original Clean', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(damaged_rgb)
        axes[0, 1].set_title('Damaged Input', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(restored_rgb)
        axes[0, 2].set_title('LaMa Only (No Enhancement)', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
        
        axes[1, 0].imshow(sharp_rgb)
        axes[1, 0].set_title('Sharp Mode (Recommended)', fontsize=12, fontweight='bold', color='green')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(balanced_rgb)
        axes[1, 1].set_title('Balanced Mode', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')
        
        axes[1, 2].imshow(detail_rgb)
        axes[1, 2].set_title('Detail Mode', fontsize=12, fontweight='bold')
        axes[1, 2].axis('off')
    else:
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        axes[0, 0].imshow(damaged_rgb)
        axes[0, 0].set_title('Damaged Input', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(restored_rgb)
        axes[0, 1].set_title('LaMa Only', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(sharp_rgb)
        axes[0, 2].set_title('Sharp Mode ✓', fontsize=12, fontweight='bold', color='green')
        axes[0, 2].axis('off')
        
        axes[1, 0].imshow(balanced_rgb)
        axes[1, 0].set_title('Balanced Mode', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(detail_rgb)
        axes[1, 1].set_title('Detail Mode', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')
        
        axes[1, 2].axis('off')
    
    plt.suptitle('Enhancement Mode Comparison', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig('all_modes_comparison.png', dpi=150, bbox_inches='tight')
    
    # Save individual results
    cv2.imwrite('result_lama_only.jpg', restored)
    cv2.imwrite('result_sharp.jpg', enhanced_sharp)
    cv2.imwrite('result_balanced.jpg', enhanced_balanced)
    cv2.imwrite('result_detail.jpg', enhanced_detail)
    
    print("\n" + "="*60)
    print("COMPARISON COMPLETE")
    print("="*60)
    print("✓ Saved comparison: all_modes_comparison.png")
    print("\nIndividual results:")
    print("  - result_lama_only.jpg (no enhancement)")
    print("  - result_sharp.jpg (sharp mode - RECOMMENDED)")
    print("  - result_balanced.jpg (balanced mode)")
    print("  - result_detail.jpg (detail mode)")
    print("\nRecommendation: Use 'sharp' mode for best quality without blur")
    print("="*60 + "\n")
    
    plt.show()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--damaged', type=str, default='data/val_small_masks/damaged/0801.png')
    parser.add_argument('--mask', type=str, default='data/val_small_masks/masks/0801.png')
    parser.add_argument('--clean', type=str, default='data/val_small_masks/clean/0801.png')
    
    args = parser.parse_args()
    
    compare_all_modes(args.damaged, args.mask, args.clean)
