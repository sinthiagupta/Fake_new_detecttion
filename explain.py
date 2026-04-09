import pandas as pd
import numpy as np
import pickle
import os
import torch
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import BertTokenizer, BertForSequenceClassification
from lime.lime_text import LimeTextExplainer
import shap

os.makedirs('outputs', exist_ok=True)

# Load test data
print("Loading data...")
X_test = pd.read_csv('data/X_test.csv')['cleaned'].astype(str).tolist()
y_test = pd.read_csv('data/y_test.csv')['label'].tolist()

# Load tokenizer and BiLSTM
with open('models/tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

MAX_LEN = 300
print("Loading BiLSTM model...")
bilstm_model = load_model('models/bilstm_model.h5')

# Load BERT
print("Loading BERT model...")
device = torch.device('cpu')
bert_tokenizer = BertTokenizer.from_pretrained('models/bert_finetuned')
bert_model = BertForSequenceClassification.from_pretrained('models/bert_finetuned')
bert_model = bert_model.to(device)
bert_model.eval()

# Sample articles - 2 fake, 1 real
samples_fake = [i for i, y in enumerate(y_test) if y == 0][:2]
samples_real = [i for i, y in enumerate(y_test) if y == 1][:1]
samples = samples_fake + samples_real

# ============================================
# Prediction functions
# ============================================
def bilstm_predict_proba(texts):
    seqs = pad_sequences(tokenizer.texts_to_sequences(texts), maxlen=MAX_LEN)
    probs = bilstm_model.predict(seqs, verbose=0)
    return np.hstack([1 - probs, probs])

def bert_predict_proba(texts):
    inputs = bert_tokenizer(
        list(texts),
        max_length=256,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    ).to(device)
    with torch.no_grad():
        outputs = bert_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()
    return probs

# ============================================
# LIME - BiLSTM
# ============================================
print("\nGenerating LIME explanations for BiLSTM...")
explainer_lime = LimeTextExplainer(class_names=['Fake', 'Real'])

for idx, sample_idx in enumerate(samples):
    text = X_test[sample_idx]
    true_label = 'Fake' if y_test[sample_idx] == 0 else 'Real'
    exp = explainer_lime.explain_instance(
        text, bilstm_predict_proba,
        num_features=10, num_samples=500
    )
    with open(f'outputs/lime_bilstm_{idx+1}_{true_label}.html', 'w', encoding='utf-8') as f:
        f.write(exp.as_html())
    fig = exp.as_pyplot_figure()
    plt.title(f'LIME BiLSTM - True Label: {true_label}')
    plt.tight_layout()
    plt.savefig(f'outputs/lime_bilstm_{idx+1}_{true_label}.png')
    plt.close()
    print(f"LIME BiLSTM {idx+1} saved - Label: {true_label}")

# ============================================
# LIME - BERT
# ============================================
print("\nGenerating LIME explanations for BERT...")

for idx, sample_idx in enumerate(samples):
    text = X_test[sample_idx]
    true_label = 'Fake' if y_test[sample_idx] == 0 else 'Real'
    exp = explainer_lime.explain_instance(
        text, bert_predict_proba,
        num_features=10, num_samples=300
    )
    with open(f'outputs/lime_bert_{idx+1}_{true_label}.html', 'w', encoding='utf-8') as f:
        f.write(exp.as_html())
    fig = exp.as_pyplot_figure()
    plt.title(f'LIME BERT - True Label: {true_label}')
    plt.tight_layout()
    plt.savefig(f'outputs/lime_bert_{idx+1}_{true_label}.png')
    plt.close()
    print(f"LIME BERT {idx+1} saved - Label: {true_label}")

# ============================================
# SHAP - BiLSTM
# ============================================
print("\nGenerating SHAP explanations for BiLSTM...")
sample_texts = [X_test[i] for i in samples[:2]]

masker = shap.maskers.Text(tokenizer=r"\W+")
explainer_shap = shap.Explainer(
    lambda x: bilstm_predict_proba(x),
    masker,
    output_names=['Fake', 'Real']
)

shap_values = explainer_shap(sample_texts)

for idx in range(len(shap_values)):
    true_label = 'Fake' if y_test[samples[idx]] == 0 else 'Real'
    plt.figure()
    shap.plots.text(shap_values[idx], display=False)
    plt.savefig(f'outputs/shap_bilstm_{idx+1}_{true_label}.png', bbox_inches='tight')
    plt.close()
    print(f"SHAP BiLSTM {idx+1} saved - Label: {true_label}")

print("\nAll LIME and SHAP explanations saved to outputs/!")