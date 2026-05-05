"""
utils.py
Utility functions:
 - Severity keyword detection
 - Department routing
 - Response urgency estimation
 - Priority reason generation
"""

from typing import Optional

# Department routing map
CATEGORY_DEPARTMENT = {
    "Electrical": "Electrical Engineering Dept.",
    "Plumbing":   "Facilities & Plumbing Dept.",
    "Internet":   "IT & Network Operations",
    "Maintenance": "General Maintenance Dept.",
    "Security":   "Campus Security Office",
}

# Resolution time (hours) per priority per category
RESOLUTION_HOURS = {
    "High": {
        "Electrical": 2,
        "Plumbing":   3,
        "Internet":   1,
        "Maintenance": 4,
        "Security":   1,
    },
    "Medium": {
        "Electrical": 8,
        "Plumbing":   12,
        "Internet":   6,
        "Maintenance": 24,
        "Security":   8,
    },
    "Low": {
        "Electrical": 48,
        "Plumbing":   48,
        "Internet":   24,
        "Maintenance": 72,
        "Security":   48,
    },
}

# Severity keywords grouped by impact level
HIGH_SEVERITY_KEYWORDS = [
    "fire", "smoke", "flames", "burning", "gas", "explosion", "blast",
    "sparks", "electrocution", "shock", "flood", "burst", "overflow",
    "sewage", "emergency", "danger", "urgent", "critical", "immediately",
    "collapse", "broken pipe", "water everywhere", "no power", "blackout",
    "short circuit", "fumes", "toxic", "hazard", "safety", "injure",
    "injured", "blood", "unconscious", "threat", "intruder", "intrusion",
    "theft", "stolen", "vandalism", "assault", "attack",
]

MEDIUM_SEVERITY_KEYWORDS = [
    "leaking", "leak", "dripping", "slow", "intermittent", "unstable",
    "flickering", "dim", "hot", "warm", "noise", "smell", "odor",
    "crack", "broken", "not working", "malfunctioning", "faulty",
    "damaged", "worn", "loose", "rusting", "clogged", "blocked",
    "access denied", "locked", "suspicious",
]

LOW_SEVERITY_KEYWORDS = [
    "slow internet", "minor", "small", "little", "slight",
    "cosmetic", "dirty", "dusty", "paint", "scuff", "scratch",
    "stain", "bulb", "door knob", "squeaky", "noisy",
]


def detect_severity_keywords(text: str) -> dict:
    """
    Scan raw complaint text for severity keywords.
    Returns:
        {
          "level": "High" | "Medium" | "Low",
          "matched_high": [...],
          "matched_medium": [...],
          "matched_low": [...],
        }
    """
    text_lower = text.lower()

    matched_high = [kw for kw in HIGH_SEVERITY_KEYWORDS if kw in text_lower]
    matched_medium = [kw for kw in MEDIUM_SEVERITY_KEYWORDS if kw in text_lower]
    matched_low = [kw for kw in LOW_SEVERITY_KEYWORDS if kw in text_lower]

    if matched_high:
        level = "High"
    elif matched_medium:
        level = "Medium"
    else:
        level = "Low"

    return {
        "level": level,
        "matched_high": matched_high,
        "matched_medium": matched_medium,
        "matched_low": matched_low,
    }


def get_priority(text: str, ml_priority: Optional[str] = None) -> tuple[str, str, list[str]]:
    """
    Determine final priority using keyword detection + optional ML prediction.
    Keyword detection takes precedence for HIGH (safety first).

    Returns: (priority, reason, keywords_detected)
    """
    kw_result = detect_severity_keywords(text)
    all_matched = kw_result["matched_high"] + kw_result["matched_medium"] + kw_result["matched_low"]

    if kw_result["matched_high"]:
        priority = "High"
        reason = (
            f"Critical safety keywords detected: {', '.join(kw_result['matched_high'][:3])}. "
            "Immediate escalation required."
        )
    elif ml_priority == "High" and kw_result["matched_medium"]:
        priority = "High"
        reason = (
            f"ML model predicted High priority, confirmed by severity indicators: "
            f"{', '.join(kw_result['matched_medium'][:3])}."
        )
    elif ml_priority == "High":
        priority = "High"
        reason = "ML model predicted High priority based on complaint language patterns."
    elif kw_result["matched_medium"] or ml_priority == "Medium":
        priority = "Medium"
        kws = kw_result["matched_medium"] or []
        if kws:
            reason = f"Moderate issue indicators found: {', '.join(kws[:3])}."
        else:
            reason = "ML model predicted Medium priority based on complaint context."
    else:
        priority = "Low"
        if kw_result["matched_low"]:
            reason = f"Minor issue keywords: {', '.join(kw_result['matched_low'][:3])}. Non-urgent."
        else:
            reason = "No urgent keywords detected. Routine complaint assigned Low priority."

    return priority, reason, all_matched


def get_department(category: str) -> str:
    """Map complaint category to responsible department."""
    return CATEGORY_DEPARTMENT.get(category, "General Administration")


def get_estimated_resolution_hours(priority: str, category: str) -> int:
    """Return estimated resolution time in hours."""
    return RESOLUTION_HOURS.get(priority, {}).get(category, 24)


def priority_sort_key(priority: str) -> int:
    """Return numeric sort key for priority (lower = higher priority)."""
    return {"High": 0, "Medium": 1, "Low": 2}.get(priority, 3)
