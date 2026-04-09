import pandas as pd
import numpy as np
import pickle
import os
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))
os.makedirs('outputs', exist_ok=True)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

# Load WELFake
print("Loading WELFake dataset...")
df = pd.read_csv('data/WELFake_Dataset.csv')
df['content'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
df['cleaned'] = df['content'].apply(clean_text)
df = df.dropna(subset=['cleaned'])
df = df[df['cleaned'].str.strip() != '']

# Use 5000 samples for speed
df = df.sample(n=5000, random_state=42)
X_wel = df['cleaned'].tolist()
y_wel = [1 if x == 0 else 0 for x in df['label'].tolist()]
print(f"WELFake samples: {len(X_wel)}")

# Load tokenizer
with open('models/tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)
MAX_LEN = 300
X_wel_seq = pad_sequences(tokenizer.texts_to_sequences(X_wel), maxlen=MAX_LEN)

# Load RNN and BiLSTM
print("Loading RNN and BiLSTM...")
rnn_model = load_model('models/rnn_model.h5')
bilstm_model = load_model('models/bilstm_model.h5')
rnn_preds = (rnn_model.predict(X_wel_seq) > 0.5).astype(int)
bilstm_preds = (bilstm_model.predict(X_wel_seq) > 0.5).astype(int)

# BERT
print("Loading BERT model...")
device = torch.device('cpu')
bert_tokenizer = BertTokenizer.from_pretrained('models/bert_finetuned')
bert_model = BertForSequenceClassification.from_pretrained('models/bert_finetuned')
bert_model = bert_model.to(device)
bert_model.eval()

def bert_predict_wel(texts, batch_size=8):
    all_preds = []
    total = len(texts)
    for i in range(0, total, batch_size):
        batch = texts[i:i+batch_size]
        inputs = bert_tokenizer(
            batch,
            max_length=256,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        ).to(device)
        with torch.no_grad():
            outputs = bert_model(**inputs)
            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
        if i % 200 == 0:
            print(f"BERT predicting... {i}/{total}")
    return np.array(all_preds)

print("Running BERT on WELFake... (15-20 mins)")
bert_preds_wel = bert_predict_wel(X_wel, batch_size=8)

# Results
print("\n" + "="*60)
print("WELFake DATASET - OUT OF DISTRIBUTION TEST")
print("="*60)

with open('outputs/welfake_results.txt', 'w', encoding='utf-8') as f:
    f.write("WELFake Dataset - Out of Distribution Test\n")
    f.write("="*60 + "\n\n")
    for name, preds in [('RNN', rnn_preds), ('BiLSTM', bilstm_preds), ('BERT', bert_preds_wel)]:
        acc = accuracy_score(y_wel, preds)
        print(f"\n{name} Accuracy on WELFake: {acc:.4f}")
        print(classification_report(y_wel, preds, target_names=['Real', 'Fake']))
        f.write(f"{name} Accuracy on WELFake: {acc:.4f}\n")
        f.write(classification_report(y_wel, preds, target_names=['Real', 'Fake']))
        f.write("\n")

# Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for idx, (name, preds) in enumerate([('RNN', rnn_preds), ('BiLSTM', bilstm_preds), ('BERT', bert_preds_wel)]):
    cm = confusion_matrix(y_wel, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=axes[idx],
                xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    axes[idx].set_title(f'{name} on WELFake')
    axes[idx].set_ylabel('Actual')
    axes[idx].set_xlabel('Predicted')
plt.suptitle('Out-of-Distribution Test: WELFake Dataset')
plt.tight_layout()
plt.savefig('outputs/welfake_confusion_matrices.png')
print("\nWELFake results saved to outputs/!")