import pandas as pd
import numpy as np
import pickle
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, Bidirectional, LSTM, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt

os.makedirs('outputs', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Load data
print("Loading data...")
X_train = pd.read_csv('data/X_train.csv')['cleaned'].astype(str).tolist()
X_test = pd.read_csv('data/X_test.csv')['cleaned'].astype(str).tolist()
y_train = pd.read_csv('data/y_train.csv')['label'].tolist()
y_test = pd.read_csv('data/y_test.csv')['label'].tolist()

# Tokenize
MAX_WORDS = 10000
MAX_LEN = 300

# Load same tokenizer from RNN
with open('models/tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=MAX_LEN)
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=MAX_LEN)

# Build BiLSTM model
print("Building BiLSTM model...")
model = Sequential([
    Embedding(MAX_WORDS, 128, input_length=MAX_LEN),
    Bidirectional(LSTM(128, return_sequences=True)),
    Dropout(0.4),
    Bidirectional(LSTM(64)),
    Dropout(0.4),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# Train
print("Training BiLSTM...")
history = model.fit(
    X_train_seq, np.array(y_train),
    epochs=5,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

# Evaluate
print("Evaluating...")
y_pred = (model.predict(X_test_seq) > 0.5).astype(int)
print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
model.save('models/bilstm_model.h5')
print("BiLSTM model saved!")

# Save evaluation results
with open('outputs/bilstm_results.txt', 'w') as f:
    f.write('Model: BiLSTM\n')
    f.write(f'Accuracy: {round(accuracy_score(y_test, y_pred), 4)}\n')
    f.write(f'F1 Score: {round(f1_score(y_test, y_pred), 4)}\n')
    f.write(f'Precision: {round(precision_score(y_test, y_pred), 4)}\n')
    f.write(f'Recall: {round(recall_score(y_test, y_pred), 4)}\n')
    f.write('\nClassification Report:\n')
    f.write(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))
    f.write('\nConfusion Matrix:\n')
    f.write(str(confusion_matrix(y_test, y_pred)))
print("Evaluation results saved!")

# Plot
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('BiLSTM Accuracy')
plt.legend()
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('BiLSTM Loss')
plt.legend()
plt.savefig('outputs/bilstm_training.png')
print("Plot saved!")