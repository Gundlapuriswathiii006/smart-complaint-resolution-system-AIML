"""
preprocess.py
Text preprocessing pipeline for complaint NLP:
 - Tokenization
 - Lowercasing
 - Stopword removal
 - Punctuation removal
 - Lemmatization
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (runs once)
def download_nltk_data():
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)

download_nltk_data()

_stop_words = set(stopwords.words("english"))
_lemmatizer = WordNetLemmatizer()

# Words that are important for classification — do NOT remove them
PRESERVE_WORDS = {
    "not", "no", "never", "broken", "leaking", "fire", "smoke",
    "flood", "emergency", "urgent", "power", "water", "internet",
    "security", "danger", "risk", "damage", "fail", "dead", "short",
    "burst", "sparks", "hot", "smell", "gas", "wire", "cable",
    "access", "lock", "door", "window", "light", "dark",
}

_custom_stop_words = _stop_words - PRESERVE_WORDS


def clean_text(text: str) -> str:
    """Remove URLs, special characters, extra whitespace."""
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Tokenize text into words."""
    return word_tokenize(text.lower())


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Remove stopwords, preserving domain-critical words."""
    return [t for t in tokens if t not in _custom_stop_words and len(t) > 1]


def lemmatize(tokens: list[str]) -> list[str]:
    """Lemmatize each token to its base form."""
    return [_lemmatizer.lemmatize(t) for t in tokens]


def preprocess(text: str) -> str:
    """
    Full preprocessing pipeline.
    Returns a cleaned, tokenized, lemmatized string ready for TF-IDF.
    """
    text = clean_text(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    return " ".join(tokens)


def get_tokens(text: str) -> list[str]:
    """Return individual preprocessed tokens (used for keyword detection)."""
    text = clean_text(text)
    tokens = tokenize(text)
    return tokens  # raw tokens for keyword matching — no stopword removal here
