# Verify the saved model file
model_size = os.path.getsize(best_model_path) / 1024
print(f"Model file: {best_model_path}")
print(f"Model size: {model_size:.1f} KB")

# Verify the confusion matrix file
cm_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
if os.path.exists(cm_path):
    cm_size = os.path.getsize(cm_path) / 1024
    print(f"\nConfusion matrix: {cm_path}")
    print(f"Confusion matrix size: {cm_size:.1f} KB")
else:
    print("\n⚠ Confusion matrix not found – run the evaluation cell first.")

# Verify the training history plot
hist_path = os.path.join(MODEL_DIR, "training_history.png")
if os.path.exists(hist_path):
    hist_size = os.path.getsize(hist_path) / 1024
    print(f"\nTraining history: {hist_path}")
    print(f"Training history size: {hist_size:.1f} KB")

print("\n" + "=" * 60)
print("📥  Download Instructions")
print("=" * 60)
print("→ Open the 'Output' tab in the right sidebar")
print("→ Download the following files:")
print(f"   1. {os.path.basename(best_model_path):30s} (model weights)")
print(f"   2. confusion_matrix.png                 (evaluation plot)")
print(f"   3. training_history.png                 (loss/acc curves)")
print("→ Place the .pth model in your local 'models/' folder to use with live_demo.py")