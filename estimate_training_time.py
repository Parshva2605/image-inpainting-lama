import time
from datetime import timedelta

# Training info
total_epochs = 50
current_epoch = 16  # Update this based on current progress
batches_per_epoch = 339

# Estimate time per epoch (you can update this after seeing actual times)
# From your logs, each epoch takes roughly 2-3 minutes
estimated_seconds_per_epoch = 150  # 2.5 minutes average

# Calculate remaining time
remaining_epochs = total_epochs - current_epoch
estimated_remaining_seconds = remaining_epochs * estimated_seconds_per_epoch

# Convert to readable format
remaining_time = timedelta(seconds=estimated_remaining_seconds)

print("=" * 50)
print("TRAINING TIME ESTIMATION")
print("=" * 50)
print(f"Total Epochs: {total_epochs}")
print(f"Current Epoch: ~{current_epoch}")
print(f"Remaining Epochs: {remaining_epochs}")
print(f"Estimated time per epoch: ~{estimated_seconds_per_epoch/60:.1f} minutes")
print(f"\nEstimated remaining time: {remaining_time}")
print(f"  ≈ {estimated_remaining_seconds/60:.0f} minutes")
print(f"  ≈ {estimated_remaining_seconds/3600:.1f} hours")
print("=" * 50)

print("\nCurrent Training Progress:")
print(f"  Best Val Loss so far: 0.0806 (Epoch 9)")
print(f"  Training Loss: ~0.054 (decreasing)")
print(f"  Status: ✓ Going well!")

print("\nWhat you'll get at the end:")
print("  ✓ best_lama_model.pth - Trained model weights")
print("  ✓ Model that removes synthetic damage from images")
print("  ✓ Can restore damaged regions to look like original")
print("  ✓ Works on images with small random masks")

print("\nModel Quality:")
print("  - Loss 0.08 = Good restoration quality")
print("  - Loss 0.05-0.06 = Very good quality (expected at end)")
print("  - Lower loss = Better restoration")
print("  - Model learns to fill damaged areas naturally")
