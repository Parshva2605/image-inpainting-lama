import os
import cv2
import numpy as np
from pathlib import Path
import random

def create_small_random_masks(image_shape, num_masks=5, mask_size_range=(10, 50)):
    """Create small random rectangular masks"""
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    
    for _ in range(num_masks):
        # Random mask size
        mask_h = random.randint(mask_size_range[0], mask_size_range[1])
        mask_w = random.randint(mask_size_range[0], mask_size_range[1])
        
        # Random position
        x = random.randint(0, max(0, w - mask_w))
        y = random.randint(0, max(0, h - mask_h))
        
        # Draw rectangle
        mask[y:y+mask_h, x:x+mask_w] = 255
    
    return mask

def apply_damage_with_mask(image, mask):
    """Apply synthetic damage using mask"""
    damaged = image.copy()
    # Fill masked regions with random noise or white
    damaged[mask == 255] = np.random.randint(0, 255, size=damaged[mask == 255].shape)
    return damaged

def process_dataset(input_dir, output_base_dir, num_masks=5, mask_size_range=(10, 50)):
    """Process images and create new dataset with small masks"""
    
    input_path = Path(input_dir)
    output_clean = Path(output_base_dir) / 'clean'
    output_damaged = Path(output_base_dir) / 'damaged'
    output_masks = Path(output_base_dir) / 'masks'
    
    # Create output directories
    output_clean.mkdir(parents=True, exist_ok=True)
    output_damaged.mkdir(parents=True, exist_ok=True)
    output_masks.mkdir(parents=True, exist_ok=True)
    
    # Get all images
    image_files = list(input_path.glob('*.jpg')) + list(input_path.glob('*.png'))
    
    print(f"Processing {len(image_files)} images...")
    
    for idx, img_path in enumerate(image_files):
        # Read image
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        # Create small random mask
        mask = create_small_random_masks(img.shape, num_masks, mask_size_range)
        
        # Apply damage
        damaged = apply_damage_with_mask(img, mask)
        
        # Save files
        filename = img_path.name
        cv2.imwrite(str(output_clean / filename), img)
        cv2.imwrite(str(output_damaged / filename), damaged)
        cv2.imwrite(str(output_masks / filename), mask)
        
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(image_files)} images")
    
    print(f"Done! Dataset saved to {output_base_dir}")

if __name__ == "__main__":
    # Process training data
    print("Creating training dataset with small masks...")
    process_dataset(
        input_dir='data/train',
        output_base_dir='data/train_small_masks',
        num_masks=random.randint(3, 8),  # Random 3-8 small masks per image
        mask_size_range=(15, 60)  # Small mask sizes
    )
    
    # Process validation data
    print("\nCreating validation dataset with small masks...")
    process_dataset(
        input_dir='data/val',
        output_base_dir='data/val_small_masks',
        num_masks=random.randint(3, 8),
        mask_size_range=(15, 60)
    )
