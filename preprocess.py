import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
import pickle

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Load datasets
print("Loading data...")
true_df = pd.read_csv('data/True.csv')
fake_df = pd.read_csv('data/Fake.csv')

# Add labels
true_df['label'] = 1  # Real = 1
fake_df['label'] = 0  # Fake = 0

# Combine
df = pd.concat([true_df, fake_df], ignore_index=True)

# Combine title and text
df['content'] = df['title'] + ' ' + df['text']

# Clean text function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

print("Cleaning text...")
df['cleaned'] = df['content'].apply(clean_text)

# Remove duplicates and nulls
df = df.drop_duplicates(subset=['cleaned'])
df = df.dropna(subset=['cleaned'])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned'], df['label'], 
    test_size=0.2, 
    random_state=42,
    stratify=df['label']
)

# Save
X_train.to_csv('data/X_train.csv', index=False)
X_test.to_csv('data/X_test.csv', index=False)
y_train.to_csv('data/y_train.csv', index=False)
y_test.to_csv('data/y_test.csv', index=False)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print(f"Label distribution:\n{df['label'].value_counts()}")
print("Preprocessing done!")