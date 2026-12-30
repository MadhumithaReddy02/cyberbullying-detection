"""Trains the CNN-LSTM model and compares it with traditional classifiers."""
import os
import pickle

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from tensorflow.keras import layers

from preprocess import clean_text

tf.keras.utils.set_random_seed(42)
os.makedirs("models", exist_ok=True)

# 1. Load data. class 0 = hate speech, 1 = offensive, 2 = neither
df = pd.read_csv("data/tweets.csv")
df["text"] = df["tweet"].apply(clean_text)
df = df[df["text"] != ""].drop_duplicates("text")
df["label"] = (df["class"] != 2).astype(int)  # 1 = bullying, 0 = not bullying
print(df["label"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    df["text"].values, df["label"].values,
    test_size=0.2, random_state=42, stratify=df["label"])

results = []


def evaluate(name, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_test, y_pred, average="macro")
    results.append({"Model": name, "Accuracy": accuracy_score(y_test, y_pred),
                    "Precision": p, "Recall": r, "F1": f})
    print(f"{name} done")


# 2. Traditional classifiers on TF-IDF features
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
train_tfidf = tfidf.fit_transform(X_train)
test_tfidf = tfidf.transform(X_test)

for name, model in [
    ("SVM", LinearSVC()),
    ("Naive Bayes", MultinomialNB()),
    ("KNN", KNeighborsClassifier(n_neighbors=5, metric="cosine")),
    ("Decision Tree", DecisionTreeClassifier(random_state=42)),
    ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
]:
    model.fit(train_tfidf, y_train)
    evaluate(name, model.predict(test_tfidf))

# 3. CNN-LSTM with learned word embeddings
vectorizer = layers.TextVectorization(max_tokens=20000, output_sequence_length=40,
                                      standardize=None)
vectorizer.adapt(X_train)
train_seq = vectorizer(X_train).numpy()
test_seq = vectorizer(X_test).numpy()

model = tf.keras.Sequential([
    layers.Input(shape=(40,)),
    layers.Embedding(20000, 100),
    layers.SpatialDropout1D(0.3),
    layers.Conv1D(64, 5, padding="same", activation="relu"),
    layers.MaxPooling1D(2),
    layers.LSTM(64),
    layers.Dropout(0.4),
    layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
# class_weight balances the data (most tweets in it are abusive)
weights = {c: len(y_train) / (2 * np.sum(y_train == c)) for c in (0, 1)}
model.fit(train_seq, y_train, class_weight=weights, validation_split=0.1, epochs=8, batch_size=64,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])

y_pred = (model.predict(test_seq) > 0.5).astype(int).ravel()
evaluate("CNN-LSTM", y_pred)

# 4. Save model, vocabulary and results
model.save("models/cnn_lstm.keras")
with open("models/vocab.pkl", "wb") as f:
    pickle.dump(vectorizer.get_vocabulary(), f)

table = pd.DataFrame(results).round(4)
table.to_csv("models/results.csv", index=False)
print("\n", table.to_string(index=False))
print("\nCNN-LSTM confusion matrix [rows = actual, columns = predicted]")
print(confusion_matrix(y_test, y_pred))
