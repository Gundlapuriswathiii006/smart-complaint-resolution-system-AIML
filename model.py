"""
model.py
ML model training, persistence, and loading.
 - TF-IDF vectorizer
 - Naive Bayes category classifier
 - Logistic Regression priority classifier
 - Inline training data (no external dataset required)
"""

import os
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from preprocess import preprocess

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
CATEGORY_MODEL_PATH = os.path.join(MODEL_DIR, "category_model.pkl")
PRIORITY_MODEL_PATH = os.path.join(MODEL_DIR, "priority_model.pkl")

# ---------------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------------
TRAINING_DATA = [
    # (raw_text, category, priority)
    # Electrical
    ("The lights in my room keep flickering constantly", "Electrical", "Medium"),
    ("There are sparks coming from the electrical outlet near my desk", "Electrical", "High"),
    ("Power socket in room 204 is not working at all", "Electrical", "Medium"),
    ("The entire floor has no electricity since last night", "Electrical", "High"),
    ("I smell burning from the fuse box on the second floor", "Electrical", "High"),
    ("Light bulb in corridor needs replacement", "Electrical", "Low"),
    ("Fan in room is not working properly", "Electrical", "Low"),
    ("There was a short circuit in the lab room", "Electrical", "High"),
    ("Electrical wiring is exposed near window in block B", "Electrical", "High"),
    ("Switch in bathroom gives a small shock when touched", "Electrical", "High"),
    ("Generator backup failed during power cut last night", "Electrical", "Medium"),
    ("One of the tube lights in room 101 is dim", "Electrical", "Low"),
    # Plumbing
    ("Water is leaking from the pipe under the sink", "Plumbing", "Medium"),
    ("Sewage is overflowing in the washroom near the canteen", "Plumbing", "High"),
    ("Tap in my room is dripping all night and wasting water", "Plumbing", "Low"),
    ("The toilet flush is broken and water keeps running", "Plumbing", "Medium"),
    ("There is a burst pipe on the ground floor flooding the hallway", "Plumbing", "High"),
    ("Hot water is not available in the hostel showers", "Plumbing", "Medium"),
    ("Drain in the bathroom is clogged and water is not draining", "Plumbing", "Medium"),
    ("Water supply has been cut off on the third floor", "Plumbing", "High"),
    ("There is a foul smell coming from the bathroom drain", "Plumbing", "Medium"),
    ("Water heater is not functioning in block C", "Plumbing", "Low"),
    ("Pipe leakage in the ceiling is dripping onto my bed", "Plumbing", "High"),
    ("Washroom sink tap has been broken for a week", "Plumbing", "Low"),
    # Internet
    ("The Wi-Fi has been down for the past 3 days", "Internet", "High"),
    ("Internet speed is very slow and I cannot attend online classes", "Internet", "Medium"),
    ("Cannot connect to the campus network from my laptop", "Internet", "Medium"),
    ("Wi-Fi password is not working for new students", "Internet", "Medium"),
    ("Network connection drops every few minutes in the library", "Internet", "Medium"),
    ("Internet is completely unavailable in block D", "Internet", "High"),
    ("LAN cable port in my room is not working", "Internet", "Low"),
    ("Cannot access e-learning portal from hostel network", "Internet", "Medium"),
    ("Router in corridor needs to be restarted frequently", "Internet", "Low"),
    ("Bandwidth is extremely limited during evening hours", "Internet", "Low"),
    ("VPN is blocked on campus network for remote work", "Internet", "Medium"),
    ("No internet connectivity for the past 24 hours urgently need access", "Internet", "High"),
    # Maintenance
    ("The ceiling fan in room 312 is making loud noise", "Maintenance", "Low"),
    ("Window glass in my room is cracked and needs replacement", "Maintenance", "Medium"),
    ("Door lock in room 205 is broken and I cannot lock my room", "Maintenance", "High"),
    ("Mattress in my hostel room is torn and unusable", "Maintenance", "Low"),
    ("Paint is peeling off the walls in block A second floor", "Maintenance", "Low"),
    ("Roof is leaking during rain flooding my room", "Maintenance", "High"),
    ("AC unit in the computer lab is not working", "Maintenance", "Medium"),
    ("Lift is out of service and I have heavy luggage", "Maintenance", "Medium"),
    ("Gate hinge is broken and the main entrance gate cannot close", "Maintenance", "High"),
    ("Chair and table in room 402 are broken", "Maintenance", "Low"),
    ("Walls have black mold growth and causing breathing issues", "Maintenance", "High"),
    ("Window does not close properly and wind comes in at night", "Maintenance", "Low"),
    # Security
    ("Unknown person was seen loitering near the girls hostel late at night", "Security", "High"),
    ("CCTV camera in block B corridor is not working", "Security", "Medium"),
    ("My laptop was stolen from the study room yesterday", "Security", "High"),
    ("The main entrance gate has no security guard at night", "Security", "High"),
    ("I received a threatening message from an unknown number", "Security", "High"),
    ("Biometric attendance machine is malfunctioning", "Security", "Low"),
    ("Visitor entry register is not being maintained properly", "Security", "Low"),
    ("Strange noise outside hostel at 2am possible intruder", "Security", "High"),
    ("Security camera footage is unavailable for last week", "Security", "Medium"),
    ("Lost my student ID card and access badge", "Security", "Low"),
    ("Unauthorized vehicle parked inside campus premises", "Security", "Medium"),
    ("Fire exit door is locked from inside creating safety hazard", "Security", "High"),
]


def _build_training_arrays():
    texts = [preprocess(row[0]) for row in TRAINING_DATA]
    categories = [row[1] for row in TRAINING_DATA]
    priorities = [row[2] for row in TRAINING_DATA]
    return texts, categories, priorities


def train_models(verbose: bool = True) -> dict:
    """Train both category and priority classifiers. Return accuracy metrics."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    texts, categories, priorities = _build_training_arrays()

    # --- Category model (Naive Bayes) ---
    cat_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=5000,
            sublinear_tf=True,
        )),
        ("clf", MultinomialNB(alpha=0.5)),
    ])
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        texts, categories, test_size=0.2, random_state=42, stratify=categories
    )
    cat_pipeline.fit(X_train_c, y_train_c)
    cat_acc = accuracy_score(y_test_c, cat_pipeline.predict(X_test_c))

    # --- Priority model (Logistic Regression) ---
    pri_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=5000,
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=42,
        )),
    ])
    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
        texts, priorities, test_size=0.2, random_state=42, stratify=priorities
    )
    pri_pipeline.fit(X_train_p, y_train_p)
    pri_acc = accuracy_score(y_test_p, pri_pipeline.predict(X_test_p))

    # Retrain on full dataset for production use
    cat_pipeline.fit(texts, categories)
    pri_pipeline.fit(texts, priorities)

    with open(CATEGORY_MODEL_PATH, "wb") as f:
        pickle.dump(cat_pipeline, f)
    with open(PRIORITY_MODEL_PATH, "wb") as f:
        pickle.dump(pri_pipeline, f)

    if verbose:
        print(f"[model] Category model accuracy (test split): {cat_acc:.2%}")
        print(f"[model] Priority model accuracy (test split): {pri_acc:.2%}")
        print(f"[model] Models saved to {MODEL_DIR}/")

    return {"category_accuracy": cat_acc, "priority_accuracy": pri_acc}


def load_models() -> tuple:
    """Load trained models from disk. Train first if not present."""
    if not os.path.exists(CATEGORY_MODEL_PATH) or not os.path.exists(PRIORITY_MODEL_PATH):
        print("[model] Models not found — training now...")
        train_models()
    with open(CATEGORY_MODEL_PATH, "rb") as f:
        cat_model = pickle.load(f)
    with open(PRIORITY_MODEL_PATH, "rb") as f:
        pri_model = pickle.load(f)
    return cat_model, pri_model


if __name__ == "__main__":
    print("Training models...")
    metrics = train_models(verbose=True)
    print(f"Done. Metrics: {metrics}")
