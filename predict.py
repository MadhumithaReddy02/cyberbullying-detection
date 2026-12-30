"""Checks a message using the trained model plus a small phrase check."""
import pickle
import re

import tensorflow as tf

from preprocess import clean_text

model = tf.keras.models.load_model("models/cnn_lstm.keras")
with open("models/vocab.pkl", "rb") as f:
    vocab = pickle.load(f)

vectorizer = tf.keras.layers.TextVectorization(
    output_sequence_length=40, standardize=None, vocabulary=vocab[2:])

START = r"\b(?:you are|you're|youre|u r|ur|you r) (?:(?:so|such|a|an|very|really|too) )*"
INSULT = START + r"(?:dumb|stupid|idiot|ugly|loser|useless|worthless|fat|pathetic)\b|\bnobody likes (?:you|u)\b"
COMMENT = START + r"(?:hot|sexy)\b"


def predict(message):
    """Returns the model's bullying score (0 to 1), or None if no usable words."""
    cleaned = clean_text(message)
    if not cleaned:
        return None
    return float(model.predict(vectorizer([cleaned]), verbose=0)[0][0])


def check(message):
    """Returns (result, explanation)."""
    text = message.lower().replace("’", "'")
    score = predict(message)
    if re.search(INSULT, text):
        return "BULLYING", "Matched an insult phrase."
    if score is not None and score > 0.5:
        return "BULLYING", f"Model score {score:.2f}"
    if re.search(COMMENT, text):
        return "POSSIBLY INAPPROPRIATE", "Comment on appearance. It is bullying if unwanted or repeated."
    if score is None:
        return "UNKNOWN", "Please type some words."
    return "NOT BULLYING", f"Model score {score:.2f}"


if __name__ == "__main__":
    while True:
        message = input("\nType a message (or q to quit): ")
        if message.lower() == "q":
            break
        print(*check(message), sep="  -  ")