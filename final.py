"""
Final LaMa Image Restoration Script
Removes synthetic damage from images using trained LaMa model
"""
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from train_lama import SimpleInpaintingModel

class LamaRestoration:
    def __init__(self, model_path='best_lama_model.pth'):
        """Initialize LaMa model"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = SimpleInpaintingModel().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=False))
        self.model.eval()
        print(f"✓ Loaded LaMa model from {model_path}")
    
    def restore_image(self, damaged_path, mask_path):
        """Restore a single damaged image"""
        # Load images
        damaged = cv2.imread(damaged_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        h, w = damaged.shape[:2]
        
        # Resize to model input size
        damaged_resized = cv2.resize(damaged, (256, 256))
        mask_resized = cv2.resize(mask, (256, 256))
        
        # Convert to tensors
        damaged_tensor = torch.from_numpy(damaged_resized).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask_resized).unsqueeze(0).float() / 255.0
        
        damaged_tensor = damaged_tensor.unsqueeze(0).to(self.device)
        mask_tensor = mask_tensor.unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            output = self.model(damaged_tensor, mask_tensor)
        
        # Convert back to image
        output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
        output = (output * 255).astype(np.uint8)
        restored = cv2.resize(output, (w, h))
        
        return restored
    
    def process_and_compare(self, num_images=5, dataset='val'):
        """Process multiple images and show comparison"""
        
        print(f"\nProcessing {num_images} images from {dataset} set...")
        
        # Setup paths
        clean_dir = Path(f'data/{dataset}_small_masks/clean')
        damaged_dir = Path(f'data/{dataset}_small_masks/damaged')
        mask_dir = Path(f'data/{dataset}_small_masks/masks')
        output_dir = Path('final_results')
        
        output_dir.mkdir(exist_ok=True)
        
        # Get image files
        image_files = sorted(list(clean_dir.glob('*.jpg')) + list(clean_dir.glob('*.png')))[:num_images]
        
        if len(image_files) == 0:
            print(f"No images found in {clean_dir}")
            return
        
        # Create figure for comparison
        fig, axes = plt.subplots(num_images, 4, figsize=(16, num_images * 4))
        
        if num_images == 1:
            axes = axes.reshape(1, -1)
        
        print("\nRestoring images...")
        
        for idx, img_file in enumerate(image_files):
            filename = img_file.name
            print(f"  [{idx+1}/{num_images}] {filename}")
            
            # Load images
            clean = cv2.imread(str(clean_dir / filename))
            damaged = cv2.imread(str(damaged_dir / filename))
            mask = cv2.imread(str(mask_dir / filename), cv2.IMREAD_GRAYSCALE)
            
            # Restore
            restored = self.restore_image(str(damaged_dir / filename), str(mask_dir / filename))
            
            # Save restored image
            output_path = output_dir / f'restored_{filename}'
            cv2.imwrite(str(output_path), restored)
            
            # Convert BGR to RGB for display
            clean_rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
            damaged_rgb = cv2.cvtColor(damaged, cv2.COLOR_BGR2RGB)
            restored_rgb = cv2.cvtColor(restored, cv2.COLOR_BGR2RGB)
            
            # Plot
            axes[idx, 0].imshow(clean_rgb)
            axes[idx, 0].set_title('Original Clean', fontsize=10, fontweight='bold')
            axes[idx, 0].axis('off')
            
            axes[idx, 1].imshow(damaged_rgb)
            axes[idx, 1].set_title('Damaged Input', fontsize=10, fontweight='bold')
            axes[idx, 1].axis('off')
            
            axes[idx, 2].imshow(mask, cmap='gray')
            axes[idx, 2].set_title('Damage Mask', fontsize=10, fontweight='bold')
            axes[idx, 2].axis('off')
            
            axes[idx, 3].imshow(restored_rgb)
            axes[idx, 3].set_title('Restored Output', fontsize=10, fontweight='bold', color='green')
            axes[idx, 3].axis('off')
        
        plt.suptitle(f'LaMa Image Restoration - {num_images} Samples', 
                     fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        # Save comparison
        comparison_path = 'final_comparison.png'
        plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Saved comparison: {comparison_path}")
        print(f"✓ Restored images saved in: {output_dir}/")
        
        plt.show()
    
    def restore_single(self, damaged_path, mask_path, output_path='restored.jpg'):
        """Restore a single image and save"""
        print(f"\nRestoring: {damaged_path}")
        
        restored = self.restore_image(damaged_path, mask_path)
        cv2.imwrite(output_path, restored)
        
        print(f"✓ Saved restored image: {output_path}")
        
        # Show comparison
        damaged = cv2.imread(damaged_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        damaged_rgb = cv2.cvtColor(damaged, cv2.COLOR_BGR2RGB)
        restored_rgb = cv2.cvtColor(restored, cv2.COLOR_BGR2RGB)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(damaged_rgb)
        axes[0].set_title('Damaged Input', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title('Damage Mask', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        axes[2].imshow(restored_rgb)
        axes[2].set_title('Restored Output', fontsize=12, fontweight='bold', color='green')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig('single_restoration.png', dpi=150, bbox_inches='tight')
        print("✓ Saved comparison: single_restoration.png")
        plt.show()
        
        return restored

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='LaMa Image Restoration - Final Script')
    parser.add_argument('--model', type=str, default='best_lama_model.pth', 
                        help='Path to trained LaMa model')
    parser.add_argument('--num_images', type=int, default=5, 
                        help='Number of images to process and compare')
    parser.add_argument('--dataset', type=str, default='val', choices=['train', 'val'],
                        help='Dataset to use (train or val)')
    parser.add_argument('--damaged', type=str, default=None,
                        help='Path to single damaged image (optional)')
    parser.add_argument('--mask', type=str, default=None,
                        help='Path to single mask image (optional)')
    parser.add_argument('--output', type=str, default='restored.jpg',
                        help='Output path for single image restoration')
    
    args = parser.parse_args()
    
    # Initialize restoration
    print("="*60)
    print("LAMA IMAGE RESTORATION - FINAL")
    print("="*60)
    
    restorer = LamaRestoration(model_path=args.model)
    
    # Single image or batch processing
    if args.damaged and args.mask:
        # Restore single image
        restorer.restore_single(args.damaged, args.mask, args.output)
    else:
        # Process and compare multiple images
        restorer.process_and_compare(num_images=args.num_images, dataset=args.dataset)
    
    print("\n" + "="*60)
    print("RESTORATION COMPLETE!")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
