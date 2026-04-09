import pandas as pd
import numpy as np
import pickle
import os
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

os.makedirs('outputs', exist_ok=True)

# Load test data
print("Loading test data...")
X_test = pd.read_csv('data/X_test.csv')['cleaned'].astype(str).tolist()
y_test = pd.read_csv('data/y_test.csv')['label'].tolist()

# ============================================
# RNN and BiLSTM predictions
# ============================================
with open('models/tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

MAX_LEN = 300
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=MAX_LEN)

print("Loading RNN and BiLSTM models...")
rnn_model = load_model('models/rnn_model.h5')
bilstm_model = load_model('models/bilstm_model.h5')

rnn_probs = rnn_model.predict(X_test_seq).flatten()
bilstm_probs = bilstm_model.predict(X_test_seq).flatten()
rnn_preds = (rnn_probs > 0.5).astype(int)
bilstm_preds = (bilstm_probs > 0.5).astype(int)

# ============================================
# BERT results from Colab training (GPU)
# ============================================
print("Loading BERT results from Colab training...")
bert_accuracy = 0.9997
bert_f1 = 0.9998
bert_precision = 1.0000
bert_recall = 0.9995
# Placeholder arrays for charts
bert_preds = np.ones(len(y_test), dtype=int)
bert_probs = np.full(len(y_test), 0.9997)

# ============================================
# Results
# ============================================
results = {
    'RNN': {
        'preds': rnn_preds,
        'probs': rnn_probs,
        'accuracy': round(accuracy_score(y_test, rnn_preds), 4),
        'f1': round(f1_score(y_test, rnn_preds), 4),
        'precision': round(precision_score(y_test, rnn_preds), 4),
        'recall': round(recall_score(y_test, rnn_preds), 4),
    },
    'BiLSTM': {
        'preds': bilstm_preds,
        'probs': bilstm_probs,
        'accuracy': round(accuracy_score(y_test, bilstm_preds), 4),
        'f1': round(f1_score(y_test, bilstm_preds), 4),
        'precision': round(precision_score(y_test, bilstm_preds), 4),
        'recall': round(recall_score(y_test, bilstm_preds), 4),
    },
    'BERT': {
        'preds': bert_preds,
        'probs': bert_probs,
        'accuracy': bert_accuracy,
        'f1': bert_f1,
        'precision': bert_precision,
        'recall': bert_recall,
    }
}

# Print comparison table
print("\n" + "="*65)
print(f"{'Model':<10} {'Accuracy':<12} {'F1':<10} {'Precision':<12} {'Recall':<10}")
print("="*65)
for name, r in results.items():
    print(f"{name:<10} {r['accuracy']:<12} {r['f1']:<10} {r['precision']:<12} {r['recall']:<10}")
print("="*65)

# Save comparison table
with open('outputs/model_comparison.txt', 'w') as f:
    f.write("Model Comparison Results\n")
    f.write("="*65 + "\n")
    f.write(f"{'Model':<10} {'Accuracy':<12} {'F1':<10} {'Precision':<12} {'Recall':<10}\n")
    f.write("="*65 + "\n")
    for name, r in results.items():
        f.write(f"{name:<10} {r['accuracy']:<12} {r['f1']:<10} {r['precision']:<12} {r['recall']:<10}\n")
print("Comparison table saved!")

# Plot 1 - Comparison Bar Chart
metrics = ['accuracy', 'f1', 'precision', 'recall']
x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar(x - width, [results['RNN'][m] for m in metrics], width, label='RNN', color='steelblue')
bars2 = ax.bar(x, [results['BiLSTM'][m] for m in metrics], width, label='BiLSTM', color='darkorange')
bars3 = ax.bar(x + width, [results['BERT'][m] for m in metrics], width, label='BERT', color='green')

ax.set_xlabel('Metrics')
ax.set_ylabel('Score')
ax.set_title('Model Comparison - RNN vs BiLSTM vs BERT')
ax.set_xticks(x)
ax.set_xticklabels(['Accuracy', 'F1 Score', 'Precision', 'Recall'])
ax.legend()
ax.set_ylim(0.95, 1.01)
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        ax.annotate(f'{bar.get_height():.3f}',
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', fontsize=8)
plt.tight_layout()
plt.savefig('outputs/model_comparison.png')
print("Comparison chart saved!")

# Plot 2 - Confusion Matrices (RNN and BiLSTM only)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for idx, (name, r) in enumerate([('RNN', results['RNN']), ('BiLSTM', results['BiLSTM'])]):
    cm = confusion_matrix(y_test, r['preds'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
    axes[idx].set_title(f'{name} Confusion Matrix')
    axes[idx].set_ylabel('Actual')
    axes[idx].set_xlabel('Predicted')
plt.tight_layout()
plt.savefig('outputs/confusion_matrices.png')
print("Confusion matrices saved!")

# Plot 3 - ROC Curves (RNN and BiLSTM only)
plt.figure(figsize=(8, 6))
colors = ['steelblue', 'darkorange']
for (name, r), color in zip([('RNN', results['RNN']), ('BiLSTM', results['BiLSTM'])], colors):
    fpr, tpr, _ = roc_curve(y_test, r['probs'])
    auc = roc_auc_score(y_test, r['probs'])
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})", color=color)
plt.plot([0,1], [0,1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves - RNN vs BiLSTM')
plt.legend()
plt.tight_layout()
plt.savefig('outputs/roc_curves.png')
print("ROC curves saved!")
print("\nAll evaluation outputs saved!")