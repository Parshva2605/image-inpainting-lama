"""
Analyze the trained LaMa model to see feature dimensions and parameter counts
"""
import torch
import torch.nn as nn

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

def analyze_model(checkpoint_path='best_lama_model.pth'):
    print("="*70)
    print("MODEL ARCHITECTURE ANALYSIS")
    print("="*70)
    
    # Load model
    model = SimpleInpaintingModel()
    
    # Load checkpoint if exists
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint)
        print(f"✓ Loaded checkpoint: {checkpoint_path}\n")
    except:
        print(f"⚠ Could not load checkpoint, analyzing architecture only\n")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"TOTAL PARAMETERS: {total_params:,}")
    print(f"TRAINABLE PARAMETERS: {trainable_params:,}")
    print(f"MODEL SIZE: {total_params * 4 / (1024**2):.2f} MB (float32)\n")
    
    print("="*70)
    print("LAYER-BY-LAYER FEATURE ANALYSIS")
    print("="*70)
    
    # Analyze each layer
    print("\n📥 ENCODER (Feature Extraction):")
    print("-" * 70)
    
    encoder_params = 0
    for name, module in model.named_children():
        if 'enc' in name:
            params = sum(p.numel() for p in module.parameters())
            encoder_params += params
            print(f"  {name:10s} → Output Features: {get_output_channels(module):4d} | Params: {params:,}")
    
    print(f"\n  Total Encoder Params: {encoder_params:,}")
    
    print("\n📤 DECODER (Feature Reconstruction):")
    print("-" * 70)
    
    decoder_params = 0
    for name, module in model.named_children():
        if 'dec' in name:
            params = sum(p.numel() for p in module.parameters())
            decoder_params += params
            print(f"  {name:10s} → Output Features: {get_output_channels(module):4d} | Params: {params:,}")
    
    print(f"\n  Total Decoder Params: {decoder_params:,}")
    
    # Feature map sizes at each layer
    print("\n" + "="*70)
    print("FEATURE MAP DIMENSIONS (for 256x256 input)")
    print("="*70)
    
    # Test with dummy input
    dummy_img = torch.randn(1, 3, 256, 256)
    dummy_mask = torch.randn(1, 1, 256, 256)
    
    model.eval()
    with torch.no_grad():
        x = torch.cat([dummy_img, dummy_mask], dim=1)
        
        print(f"\nInput:  {x.shape} → [Batch, Channels, Height, Width]")
        
        # Encoder
        e1 = model.enc1(x)
        print(f"Enc1:   {e1.shape} → 64 feature maps")
        
        e2 = model.enc2(model.pool(e1))
        print(f"Enc2:   {e2.shape} → 128 feature maps (downsampled)")
        
        e3 = model.enc3(model.pool(e2))
        print(f"Enc3:   {e3.shape} → 256 feature maps (downsampled)")
        
        # Decoder
        d3 = model.dec3(model.upsample(e3))
        print(f"Dec3:   {d3.shape} → 128 feature maps (upsampled)")
        
        d2 = model.dec2(model.upsample(d3))
        print(f"Dec2:   {d2.shape} → 64 feature maps (upsampled)")
        
        out = model.dec1(d2)
        print(f"Output: {out.shape} → 3 channels (RGB)")
    
    print("\n" + "="*70)
    print("FEATURE EXTRACTION SUMMARY")
    print("="*70)
    print(f"""
The model extracts features at multiple scales:

1. SHALLOW FEATURES (Enc1): 64 channels
   - Captures basic patterns (edges, colors, textures)
   - Spatial size: 256x256
   
2. MEDIUM FEATURES (Enc2): 128 channels
   - Captures mid-level patterns (shapes, object parts)
   - Spatial size: 128x128
   
3. DEEP FEATURES (Enc3): 256 channels
   - Captures high-level semantic information
   - Spatial size: 64x64
   - This is the bottleneck with most abstract features

Then decoder reconstructs the image using these features:
   - Dec3: 128 channels (combines deep features)
   - Dec2: 64 channels (combines medium features)
   - Output: 3 channels (final RGB image)

Total feature channels extracted: 64 + 128 + 256 = 448 feature maps
""")
    
    print("="*70)
    print("PARAMETER BREAKDOWN")
    print("="*70)
    print(f"Encoder: {encoder_params:,} params ({encoder_params/total_params*100:.1f}%)")
    print(f"Decoder: {decoder_params:,} params ({decoder_params/total_params*100:.1f}%)")
    print(f"Total:   {total_params:,} params")
    print("="*70)

def get_output_channels(module):
    """Get output channels from a module"""
    if isinstance(module, nn.Sequential):
        for layer in reversed(module):
            if isinstance(layer, nn.Conv2d):
                return layer.out_channels
    elif isinstance(module, nn.Conv2d):
        return module.out_channels
    return 0

if __name__ == "__main__":
    analyze_model('best_lama_model.pth')
