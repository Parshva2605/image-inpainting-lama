"""
Simple two-stage restoration using GFPGAN's inference script
"""
import subprocess
import cv2
import torch
import numpy as np
from pathlib import Path
from train_lama import SimpleInpaintingModel
import shutil
import os

def stage1_lama_restore(damaged_path, mask_path, output_path, model_path='best_lama_model.pth'):
    """Stage 1: LaMa inpainting"""
    print("\n[Stage 1] Running LaMa inpainting...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = SimpleInpaintingModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    model.eval()
    
    # Load images
    damaged = cv2.imread(damaged_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    h, w = damaged.shape[:2]
    
    # Resize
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
    output = cv2.resize(output, (w, h))
    
    # Save
    cv2.imwrite(output_path, output)
    print(f"  ✓ Stage 1 complete: {output_path}")
    
    return output_path

def stage2_gfpgan_enhance(input_path, output_dir='results_gfpgan'):
    """Stage 2: GFPGAN enhancement using inference script"""
    print("\n[Stage 2] Running GFPGAN enhancement...")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Copy input to GFPGAN/inputs folder
    gfpgan_input_dir = 'GFPGAN/inputs/whole_imgs'
    os.makedirs(gfpgan_input_dir, exist_ok=True)
    
    input_filename = Path(input_path).name
    gfpgan_input_path = os.path.join(gfpgan_input_dir, input_filename)
    shutil.copy(input_path, gfpgan_input_path)
    
    # Run GFPGAN inference
    cmd = [
        'python', 'inference_gfpgan.py',
        '-i', 'inputs/whole_imgs',
        '-o', 'results',
        '-v', '1.4',
        '-s', '2',
        '--bg_upsampler', 'realesrgan'
    ]
    
    try:
        result = subprocess.run(cmd, cwd='GFPGAN', capture_output=True, text=True)
        
        if result.returncode == 0:
            print("  ✓ GFPGAN enhancement complete")
            
            # Find output file
            gfpgan_output = f'GFPGAN/results/restored_imgs/{input_filename}'
            
            if os.path.exists(gfpgan_output):
                # Copy to our output directory
                final_output = os.path.join(output_dir, f'final_enhanced_{input_filename}')
                shutil.copy(gfpgan_output, final_output)
                print(f"  ✓ Final output: {final_output}")
                return final_output
            else:
                print(f"  ⚠ Output not found at {gfpgan_output}")
                return None
        else:
            print(f"  ⚠ GFPGAN failed: {result.stderr}")
            return None
            
    except Exception as e:
        print(f"  ⚠ Error running GFPGAN: {e}")
        return None

def two_stage_restore(damaged_path, mask_path, output_dir='results_two_stage'):
    """Complete two-stage restoration pipeline"""
    
    print("="*60)
    print("TWO-STAGE RESTORATION: LaMa + GFPGAN")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Stage 1: LaMa
    stage1_output = os.path.join(output_dir, 'stage1_lama.jpg')
    stage1_lama_restore(damaged_path, mask_path, stage1_output)
    
    # Stage 2: GFPGAN
    final_output = stage2_gfpgan_enhance(stage1_output, output_dir)
    
    if final_output:
        print(f"\n✓ Two-stage restoration complete!")
        print(f"  Stage 1 (LaMa): {stage1_output}")
        print(f"  Stage 2 (GFPGAN): {final_output}")
    else:
        print(f"\n⚠ Only Stage 1 completed: {stage1_output}")
    
    print("="*60)
    
    return stage1_output, final_output

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--damaged', type=str, default='data/val_small_masks/damaged/0801.png')
    parser.add_argument('--mask', type=str, default='data/val_small_masks/masks/0801.png')
    parser.add_argument('--output_dir', type=str, default='results_two_stage')
    
    args = parser.parse_args()
    
    two_stage_restore(args.damaged, args.mask, args.output_dir)
