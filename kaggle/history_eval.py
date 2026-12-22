# ──────────────────────────── Plot Training History ────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(train_losses, label="Train Loss", linewidth=2)
ax1.plot(val_losses, label="Val Loss", linewidth=2)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.set_title("Training & Validation Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(train_accs, label="Train Acc", linewidth=2)
ax2.plot(val_accs, label="Val Acc", linewidth=2)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.set_title("Training & Validation Accuracy")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "training_history.png"), dpi=150)
plt.show()

# ──────────────────────────── Final Evaluation 
print("\n" + "=" * 60)
print("Loading best model for final evaluation...")
checkpoint = torch.load(best_model_path, weights_only=False)
model.load_state_dict(checkpoint["model_state_dict"])

_, final_acc, preds, true_labels = evaluate(model, test_loader, criterion)
print(f"Best Validation Accuracy: {final_acc:.1%}")

all_label_indices = list(range(num_classes))
class_names = [idx_to_label[i] for i in all_label_indices]
print("\nClassification Report:")
print(classification_report(
    true_labels, preds,
    labels=all_label_indices,
    target_names=class_names,
    zero_division=0,
))

# ──────────────────────────── TP / FP / FN / TN Per Class ──────────────
from sklearn.metrics import confusion_matrix, multilabel_confusion_matrix
import seaborn as sns

preds_arr = np.array(preds)
true_arr = np.array(true_labels)

# multilabel_confusion_matrix returns shape (num_classes, 2, 2)
# each 2×2:  [[TN, FP],
#              [FN, TP]]
mcm = multilabel_confusion_matrix(true_arr, preds_arr, labels=all_label_indices)

print("\n" + "=" * 60)
print("Per-Class TP / FP / FN / TN")
print(f"{'Class':>10} | {'TP':>6} | {'FP':>6} | {'FN':>6} | {'TN':>6}")
print("-" * 50)

for idx, name in enumerate(class_names):
    tn, fp, fn, tp = mcm[idx].ravel()
    print(f"{name:>10} | {tp:>6} | {fp:>6} | {fn:>6} | {tn:>6}")

# Totals (micro-averaged)
total_tp = mcm[:, 1, 1].sum()
total_fp = mcm[:, 0, 1].sum()
total_fn = mcm[:, 1, 0].sum()
total_tn = mcm[:, 0, 0].sum()
print("-" * 50)
print(f"{'TOTAL':>10} | {total_tp:>6} | {total_fp:>6} | {total_fn:>6} | {total_tn:>6}")

# ──────────────────────────── Confusion Matrix ─────────────────────────
cm = confusion_matrix(true_arr, preds_arr, labels=all_label_indices)

# Dynamic figure size based on number of classes
fig_size = max(10, num_classes * 0.45)
fig, ax = plt.subplots(figsize=(fig_size, fig_size))

sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=class_names, yticklabels=class_names,
    linewidths=0.5, linecolor="grey",
    cbar_kws={"shrink": 0.8},
    ax=ax,
)
ax.set_xlabel("Predicted Label", fontsize=13)
ax.set_ylabel("True Label", fontsize=13)
ax.set_title("Confusion Matrix", fontsize=15, fontweight="bold")
plt.xticks(rotation=45, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()

confusion_matrix_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
plt.savefig(confusion_matrix_path, dpi=150)
plt.show()
print(f"\n✓ Confusion matrix saved to: {confusion_matrix_path}")

print(f"\nModel saved at: {best_model_path}")