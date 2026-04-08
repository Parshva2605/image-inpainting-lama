import torch
import cv2
import numpy as np
import argparse
from pathlib import Path
from train_lama import SimpleInpaintingModel

def infer(model, image_path, mask_path=None, device='cuda'):
    """Run inference on a single image"""
    model.eval()
    
    # Load image
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    
    # Resize to model input size
    img_resized = cv2.resize(img, (256, 256))
    
    # If no mask provided, create empty mask
    if mask_path is None:
        mask = np.zeros((256, 256), dtype=np.uint8)
    else:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (256, 256))
    
    # Convert to tensors
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    mask_tensor = torch.from_numpy(mask).unsqueeze(0).float() / 255.0
    
    # Add batch dimension
    img_tensor = img_tensor.unsqueeze(0).to(device)
    mask_tensor = mask_tensor.unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        output = model(img_tensor, mask_tensor)
    
    # Convert back to image
    output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
    output = (output * 255).astype(np.uint8)
    
    # Resize back to original size
    output = cv2.resize(output, (w, h))
    
    return output

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True, help='Path to damaged image')
    parser.add_argument('--mask', type=str, default=None, help='Path to mask (optional)')
    parser.add_argument('--model', type=str, default='best_lama_model.pth', help='Path to model weights')
    parser.add_argument('--output', type=str, default='restored.jpg', help='Output path')
    args = parser.parse_args()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = SimpleInpaintingModel().to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    print(f"Loaded model from {args.model}")
    
    # Run inference
    restored = infer(model, args.image, args.mask, device)
    
    # Save result
    cv2.imwrite(args.output, restored)
    print(f"Restored image saved to {args.output}")
