"""
classifier.py
High-level classification interface:
 - Category classification (Naive Bayes via TF-IDF)
 - Priority classification (Logistic Regression + keyword override)
 - Returns structured prediction with confidence and explanation
"""

import numpy as np
from preprocess import preprocess
from model import load_models
from utils import get_priority, get_department, get_estimated_resolution_hours

# Load models at import time (cached for the lifetime of the process)
_category_model = None
_priority_model = None


def _get_models():
    global _category_model, _priority_model
    if _category_model is None or _priority_model is None:
        _category_model, _priority_model = load_models()
    return _category_model, _priority_model


def classify_complaint(text: str) -> dict:
    """
    Full classification pipeline for a complaint text.

    Steps:
      1. Preprocess the raw text (tokenize, clean, lemmatize)
      2. Predict category using Naive Bayes TF-IDF pipeline
      3. Predict priority using Logistic Regression TF-IDF pipeline
      4. Override priority using severity keyword detection (safety first)
      5. Assign department based on category
      6. Estimate resolution time

    Returns:
        {
          "category": str,
          "category_confidence": float,
          "priority": str,
          "priority_reason": str,
          "department": str,
          "estimated_resolution_hours": int,
          "keywords_detected": list[str],
          "ml_priority_raw": str,        # raw ML output before keyword override
        }
    """
    cat_model, pri_model = _get_models()
    processed = preprocess(text)

    # --- Category prediction ---
    cat_proba = cat_model.predict_proba([processed])[0]
    cat_classes = cat_model.classes_
    cat_idx = int(np.argmax(cat_proba))
    category = cat_classes[cat_idx]
    cat_confidence = float(cat_proba[cat_idx])

    # --- Priority prediction (ML) ---
    ml_priority = pri_model.predict([processed])[0]

    # --- Priority with keyword override ---
    priority, priority_reason, keywords_detected = get_priority(text, ml_priority)

    # --- Department routing ---
    department = get_department(category)

    # --- Resolution time estimate ---
    estimated_hours = get_estimated_resolution_hours(priority, category)

    return {
        "category": category,
        "category_confidence": round(cat_confidence, 4),
        "priority": priority,
        "priority_reason": priority_reason,
        "department": department,
        "estimated_resolution_hours": estimated_hours,
        "keywords_detected": keywords_detected,
        "ml_priority_raw": ml_priority,
    }


def get_category_probabilities(text: str) -> dict:
    """Return probabilities for all categories (for explanation/debugging)."""
    cat_model, _ = _get_models()
    processed = preprocess(text)
    proba = cat_model.predict_proba([processed])[0]
    return {cls: round(float(p), 4) for cls, p in zip(cat_model.classes_, proba)}
