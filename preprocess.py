"""Text cleaning used by both training and prediction."""
import html
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

# Keep negations and "you/your": they matter for detecting bullying.
KEEP = {"no", "not", "nor", "you", "your", "yours"}
STOPWORDS = set(stopwords.words("english")) - KEEP
SLANG = {"u": "you", "ur": "your", "r": "are", "pls": "please", "plz": "please",
         "idk": "i do not know", "kys": "kill yourself", "stfu": "shut up",
         "gtfo": "get out", "wtf": "what the fuck", "luv": "love", "thx": "thanks"}
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = html.unescape(str(text)).lower()
    text = re.sub(r"http\S+|www\.\S+|@\w+|\brt\b", " ", text)  # links, mentions, RT
    text = text.replace("can't", "can not").replace("won't", "will not").replace("n't", " not")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)  # "sooooo" -> "soo"
    text = re.sub(r"[^a-z\s]", " ", text)
    words = []
    for word in text.split():
        words.extend(SLANG.get(word, word).split())
    return " ".join(lemmatizer.lemmatize(w) for w in words if w not in STOPWORDS)
