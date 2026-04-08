"""
Analyze training results to check for overfitting/underfitting
"""
import matplotlib.pyplot as plt
import numpy as np

# Training data from your logs
epochs = list(range(1, 51))

train_losses = [
    0.0922, 0.0810, 0.0760, 0.0724, 0.0686, 0.0658, 0.0629, 0.0628, 0.0607, 0.0606,
    0.0589, 0.0573, 0.0559, 0.0557, 0.0540, 0.0536, 0.0520, 0.0514, 0.0509, 0.0495,
    0.0494, 0.0485, 0.0486, 0.0485, 0.0482, 0.0467, 0.0465, 0.0470, 0.0468, 0.0454,
    0.0455, 0.0444, 0.0441, 0.0447, 0.0440, 0.0437, 0.0435, 0.0433, 0.0426, 0.0421,
    0.0420, 0.0419, 0.0418, 0.0417, 0.0419, 0.0418, 0.0408, 0.0405, 0.0407, 0.0406
]

val_losses = [
    0.1317, 0.1055, 0.1078, 0.0923, 0.0916, 0.0968, 0.0926, 0.1048, 0.0806, 0.0820,
    0.0833, 0.0897, 0.0836, 0.0831, 0.0860, 0.0793, 0.0764, 0.0736, 0.0748, 0.0764,
    0.0764, 0.0778, 0.0770, 0.0764, 0.0763, 0.0719, 0.0713, 0.0693, 0.0694, 0.0737,
    0.0776, 0.0696, 0.0729, 0.0708, 0.0680, 0.0681, 0.0666, 0.0702, 0.0676, 0.0683,
    0.0672, 0.0670, 0.0703, 0.0661, 0.0674, 0.0642, 0.0667, 0.0639, 0.0662, 0.0662
]

# Calculate gap between train and val
gap = [val - train for train, val in zip(train_losses, val_losses)]

# Analysis
print("="*60)
print("TRAINING ANALYSIS - OVERFITTING/UNDERFITTING CHECK")
print("="*60)

print("\n1. FINAL RESULTS (Epoch 50):")
print(f"   Train Loss: {train_losses[-1]:.4f}")
print(f"   Val Loss:   {val_losses[-1]:.4f}")
print(f"   Gap:        {gap[-1]:.4f}")

print("\n2. BEST MODEL (Epoch 48):")
best_epoch = 48
print(f"   Train Loss: {train_losses[best_epoch-1]:.4f}")
print(f"   Val Loss:   {val_losses[best_epoch-1]:.4f} (BEST)")
print(f"   Gap:        {gap[best_epoch-1]:.4f}")

print("\n3. IMPROVEMENT:")
print(f"   Train: {train_losses[0]:.4f} → {train_losses[-1]:.4f} ({(1-train_losses[-1]/train_losses[0])*100:.1f}% better)")
print(f"   Val:   {val_losses[0]:.4f} → {val_losses[-1]:.4f} ({(1-val_losses[-1]/val_losses[0])*100:.1f}% better)")

print("\n4. OVERFITTING CHECK:")
avg_gap_early = np.mean(gap[:10])
avg_gap_late = np.mean(gap[-10:])
print(f"   Early epochs (1-10) gap: {avg_gap_early:.4f}")
print(f"   Late epochs (41-50) gap: {avg_gap_late:.4f}")
print(f"   Gap change: {avg_gap_late - avg_gap_early:.4f}")

if avg_gap_late > avg_gap_early + 0.01:
    print("   ⚠️  WARNING: Possible overfitting (gap increasing)")
elif avg_gap_late < avg_gap_early:
    print("   ✅ GOOD: Gap decreasing (model generalizing well)")
else:
    print("   ✅ GOOD: Gap stable (healthy training)")

print("\n5. CONVERGENCE CHECK:")
recent_train_change = abs(train_losses[-1] - train_losses[-5])
recent_val_change = abs(val_losses[-1] - val_losses[-5])
print(f"   Train loss change (last 5 epochs): {recent_train_change:.4f}")
print(f"   Val loss change (last 5 epochs):   {recent_val_change:.4f}")

if recent_train_change < 0.005 and recent_val_change < 0.01:
    print("   ✅ CONVERGED: Training has stabilized")
else:
    print("   ⚠️  Still improving, could train longer")

print("\n6. VERDICT:")
final_gap = gap[-1]
if final_gap < 0.03:
    print("   ✅ EXCELLENT: No overfitting, model generalizes well")
    verdict = "EXCELLENT"
elif final_gap < 0.05:
    print("   ✅ GOOD: Minimal overfitting, acceptable performance")
    verdict = "GOOD"
elif final_gap < 0.08:
    print("   ⚠️  FAIR: Some overfitting, but usable")
    verdict = "FAIR"
else:
    print("   ❌ OVERFITTING: Model memorizing training data")
    verdict = "OVERFITTING"

print("\n7. WHAT YOU GOT:")
if val_losses[-1] < 0.07:
    print("   ✅ HIGH QUALITY restoration model")
    quality = "HIGH"
elif val_losses[-1] < 0.10:
    print("   ✅ GOOD QUALITY restoration model")
    quality = "GOOD"
else:
    print("   ⚠️  FAIR QUALITY, could improve with more training")
    quality = "FAIR"

print("="*60)

# Plot training curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss curves
axes[0].plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
axes[0].plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
axes[0].axhline(y=val_losses[best_epoch-1], color='g', linestyle='--', 
                label=f'Best Val ({val_losses[best_epoch-1]:.4f})', alpha=0.7)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Loss', fontsize=12)
axes[0].set_title('Training vs Validation Loss', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Gap analysis
axes[1].plot(epochs, gap, 'purple', linewidth=2)
axes[1].axhline(y=0.03, color='g', linestyle='--', label='Good threshold', alpha=0.7)
axes[1].axhline(y=0.05, color='orange', linestyle='--', label='Fair threshold', alpha=0.7)
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Val Loss - Train Loss', fontsize=12)
axes[1].set_title('Overfitting Gap Analysis', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_analysis.png', dpi=150, bbox_inches='tight')
print("\n✓ Saved analysis plot to 'training_analysis.png'")

# Summary
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"Training Quality: {verdict}")
print(f"Model Quality: {quality}")
print(f"Best Val Loss: {min(val_losses):.4f} at Epoch {val_losses.index(min(val_losses))+1}")
print(f"Final Gap: {gap[-1]:.4f}")
print(f"\n✅ Training completed successfully!")
print(f"✅ Model saved as 'best_lama_model.pth'")
print(f"{'='*60}\n")
