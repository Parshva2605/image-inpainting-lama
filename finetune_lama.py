"""
Fine-tune existing LaMa model checkpoint
Loads best_lama_model.pth and continues training with lower learning rate
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from pathlib import Path
import os

class InpaintingDataset(Dataset):
    def __init__(self, clean_dir, damaged_dir, mask_dir, img_size=256):
        self.clean_dir = Path(clean_dir)
        self.damaged_dir = Path(damaged_dir)
        self.mask_dir = Path(mask_dir)
        self.img_size = img_size
        
        self.image_files = sorted(list(self.clean_dir.glob('*.jpg')) + list(self.clean_dir.glob('*.png')))
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        filename = self.image_files[idx].name
        
        # Load images
        clean = cv2.imread(str(self.clean_dir / filename))
        damaged = cv2.imread(str(self.damaged_dir / filename))
        mask = cv2.imread(str(self.mask_dir / filename), cv2.IMREAD_GRAYSCALE)
        
        # Resize
        clean = cv2.resize(clean, (self.img_size, self.img_size))
        damaged = cv2.resize(damaged, (self.img_size, self.img_size))
        mask = cv2.resize(mask, (self.img_size, self.img_size))
        
        # Convert to tensors and normalize
        clean = torch.from_numpy(clean).permute(2, 0, 1).float() / 255.0
        damaged = torch.from_numpy(damaged).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0).float() / 255.0
        
        return damaged, mask, clean

class SimpleInpaintingModel(nn.Module):
    """Simple U-Net style model"""
    def __init__(self):
        super().__init__()
        # Encoder
        self.enc1 = self.conv_block(4, 64)  # 4 channels: 3 (RGB) + 1 (mask)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        
        # Decoder
        self.dec3 = self.conv_block(256, 128)
        self.dec2 = self.conv_block(128, 64)
        self.dec1 = nn.Conv2d(64, 3, 3, padding=1)
        
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
    
    def conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, mask):
        # Concatenate image and mask
        x = torch.cat([x, mask], dim=1)
        
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        
        # Decoder
        d3 = self.dec3(self.upsample(e3))
        d2 = self.dec2(self.upsample(d3))
        out = self.dec1(d2)
        
        return torch.sigmoid(out)

def finetune_lama(train_loader, val_loader, checkpoint_path, num_epochs=20, 
                  initial_lr=0.0001, device='cuda', freeze_encoder=False):
    """
    Fine-tune existing model
    
    Args:
        checkpoint_path: Path to existing model checkpoint
        num_epochs: Number of fine-tuning epochs (default: 20)
        initial_lr: Learning rate (lower than initial training, default: 0.0001)
        freeze_encoder: If True, only train decoder layers
    """
    print(f"Fine-tuning on device: {device}")
    print(f"Loading checkpoint from: {checkpoint_path}")
    
    # Load model
    model = SimpleInpaintingModel().to(device)
    
    # Load pretrained weights
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint)
        print("✓ Successfully loaded pretrained weights")
    else:
        print(f"ERROR: Checkpoint not found at {checkpoint_path}")
        return
    
    # Optionally freeze encoder for fine-tuning
    if freeze_encoder:
        print("Freezing encoder layers...")
        for name, param in model.named_parameters():
            if 'enc' in name:
                param.requires_grad = False
        print("✓ Encoder frozen, only decoder will be trained")
    
    # Setup training
    criterion = nn.L1Loss()
    
    # Only optimize parameters that require gradients
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(trainable_params, lr=initial_lr)
    
    # Learning rate scheduler for fine-tuning
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True
    )
    
    best_val_loss = float('inf')
    
    print(f"\nStarting fine-tuning for {num_epochs} epochs...")
    print(f"Initial learning rate: {initial_lr}")
    print("="*60)
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        
        for batch_idx, (damaged, mask, clean) in enumerate(train_loader):
            damaged, mask, clean = damaged.to(device), mask.to(device), clean.to(device)
            
            # Forward pass
            output = model(damaged, mask)
            loss = criterion(output, clean)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx % 50 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] Batch [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f}")
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for damaged, mask, clean in val_loader:
                damaged, mask, clean = damaged.to(device), mask.to(device), clean.to(device)
                output = model(damaged, mask)
                loss = criterion(output, clean)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        # Update learning rate based on validation loss
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch [{epoch+1}/{num_epochs}] Train Loss: {avg_train_loss:.4f} Val Loss: {avg_val_loss:.4f} LR: {current_lr:.6f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'finetuned_lama_model.pth')
            print(f"✓ Saved improved model with val loss: {avg_val_loss:.4f}")
    
    print("\n" + "="*60)
    print("Fine-tuning completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("Model saved as: finetuned_lama_model.pth")
    print("="*60)

if __name__ == "__main__":
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create datasets
    train_dataset = InpaintingDataset(
        'data/train_small_masks/clean',
        'data/train_small_masks/damaged',
        'data/train_small_masks/masks'
    )
    
    val_dataset = InpaintingDataset(
        'data/val_small_masks/clean',
        'data/val_small_masks/damaged',
        'data/val_small_masks/masks'
    )
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=4)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Fine-tune with options
    finetune_lama(
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoint_path='best_lama_model.pth',
        num_epochs=20,              # Fewer epochs for fine-tuning
        initial_lr=0.0001,          # Lower learning rate (10x smaller than initial)
        device=device,
        freeze_encoder=False        # Set to True to only train decoder
    )
