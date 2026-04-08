"""
Two-Stage Image Restoration Pipeline:
Stage 1: LaMa - Remove synthetic damage/inpainting
Stage 2: GFPGAN/Real-ESRGAN - Enhance quality and details

This is a GOOD approach because:
1. LaMa fills in missing/damaged regions
2. GFPGAN enhances faces and overall quality
3. Real-ESRGAN can upscale and sharpen details
"""

import torch
import cv2
import numpy as np
from pathlib import Path
from train_lama import SimpleInpaintingModel

class TwoStageRestoration:
    def __init__(self, lama_model_path='best_lama_model.pth', device='cuda'):
        self.device = device
        
        # Stage 1: Load LaMa model
        print("Loading LaMa model...")
        self.lama_model = SimpleInpaintingModel().to(device)
        self.lama_model.load_state_dict(torch.load(lama_model_path, map_location=device))
        self.lama_model.eval()
        print("✓ LaMa model loaded")
        
        # Stage 2: Load GFPGAN (optional - install separately)
        self.gfpgan_available = False
        try:
            import sys
            sys.path.insert(0, 'GFPGAN')
            from gfpgan import GFPGANer
            
            # Use your existing GFPGAN model
            model_path = 'GFPGAN/experiments/pretrained_models/GFPGANv1.4.pth'
            self.gfpgan = GFPGANer(
                model_path=model_path,
                upscale=2,
                arch='clean',
                channel_multiplier=2,
                bg_enhancer=None,
                device=device
            )
            self.gfpgan_available = True
            print(f"✓ GFPGAN loaded from {model_path}")
        except Exception as e:
            print(f"⚠ GFPGAN not available: {e}")
            print("  Make sure GFPGAN folder is in the current directory")
    
    def stage1_lama_inpainting(self, damaged_img, mask_img):
        """Stage 1: Remove damage using LaMa"""
        h, w = damaged_img.shape[:2]
        
        # Resize to model input
        damaged_resized = cv2.resize(damaged_img, (256, 256))
        mask_resized = cv2.resize(mask_img, (256, 256))
        
        # Convert to tensors
        damaged_tensor = torch.from_numpy(damaged_resized).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask_resized).unsqueeze(0).float() / 255.0
        
        damaged_tensor = damaged_tensor.unsqueeze(0).to(self.device)
        mask_tensor = mask_tensor.unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            output = self.lama_model(damaged_tensor, mask_tensor)
        
        # Convert back
        output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
        output = (output * 255).astype(np.uint8)
        output = cv2.resize(output, (w, h))
        
        return output
    
    def stage2_gfpgan_enhance(self, img):
        """Stage 2: Enhance with GFPGAN"""
        if not self.gfpgan_available:
            print("⚠ GFPGAN not available, skipping enhancement")
            return img
        
        # GFPGAN expects BGR format
        _, _, enhanced_img = self.gfpgan.enhance(
            img, 
            has_aligned=False, 
            only_center_face=False, 
            paste_back=True
        )
        
        return enhanced_img
    
    def restore(self, damaged_path, mask_path, output_path='final_restored.jpg', 
                use_gfpgan=True, save_intermediate=True):
        """Full two-stage restoration pipeline"""
        
        print(f"\n{'='*60}")
        print("TWO-STAGE RESTORATION PIPELINE")
        print(f"{'='*60}")
        
        # Load images
        damaged = cv2.imread(damaged_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        print(f"Input: {damaged_path}")
        print(f"Image size: {damaged.shape}")
        
        # Stage 1: LaMa inpainting
        print("\n[Stage 1] Running LaMa inpainting...")
        stage1_output = self.stage1_lama_inpainting(damaged, mask)
        
        if save_intermediate:
            stage1_path = output_path.replace('.jpg', '_stage1_lama.jpg')
            cv2.imwrite(stage1_path, stage1_output)
            print(f"  ✓ Saved Stage 1 output: {stage1_path}")
        
        # Stage 2: GFPGAN enhancement
        if use_gfpgan and self.gfpgan_available:
            print("\n[Stage 2] Running GFPGAN enhancement...")
            final_output = self.stage2_gfpgan_enhance(stage1_output)
            print("  ✓ Enhancement complete")
        else:
            print("\n[Stage 2] Skipping GFPGAN (not available or disabled)")
            final_output = stage1_output
        
        # Save final result
        cv2.imwrite(output_path, final_output)
        print(f"\n✓ Final output saved: {output_path}")
        print(f"{'='*60}\n")
        
        return stage1_output, final_output

def compare_methods(damaged_path, mask_path):
    """Compare: Original Damaged | LaMa Only | LaMa + GFPGAN"""
    import matplotlib.pyplot as plt
    
    restorer = TwoStageRestoration()
    
    # Load damaged image
    damaged = cv2.imread(damaged_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    # Stage 1: LaMa only
    stage1_output = restorer.stage1_lama_inpainting(damaged, mask)
    
    # Stage 2: LaMa + GFPGAN
    if restorer.gfpgan_available:
        stage2_output = restorer.stage2_gfpgan_enhance(stage1_output)
    else:
        stage2_output = stage1_output
    
    # Convert BGR to RGB for display
    damaged_rgb = cv2.cvtColor(damaged, cv2.COLOR_BGR2RGB)
    stage1_rgb = cv2.cvtColor(stage1_output, cv2.COLOR_BGR2RGB)
    stage2_rgb = cv2.cvtColor(stage2_output, cv2.COLOR_BGR2RGB)
    
    # Display comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].imshow(damaged_rgb)
    axes[0].set_title('Damaged Input', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(stage1_rgb)
    axes[1].set_title('Stage 1: LaMa Only', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    axes[2].imshow(stage2_rgb)
    axes[2].set_title('Stage 2: LaMa + GFPGAN', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig('comparison_two_stage.png', dpi=150, bbox_inches='tight')
    print("Saved comparison to 'comparison_two_stage.png'")
    plt.show()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Two-stage restoration: LaMa + GFPGAN')
    parser.add_argument('--damaged', type=str, default='data/val_small_masks/damaged/0801.png')
    parser.add_argument('--mask', type=str, default='data/val_small_masks/masks/0801.png')
    parser.add_argument('--output', type=str, default='final_restored.jpg')
    parser.add_argument('--no-gfpgan', action='store_true', help='Skip GFPGAN enhancement')
    parser.add_argument('--compare', action='store_true', help='Show comparison of methods')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_methods(args.damaged, args.mask)
    else:
        restorer = TwoStageRestoration()
        restorer.restore(
            args.damaged, 
            args.mask, 
            args.output,
            use_gfpgan=not args.no_gfpgan
        )
