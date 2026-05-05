"""
app.py
Flask application entry point.
Smart Complaint Resolution System — REST API
"""

import os
import json
from datetime import datetime, timezone
from flask import Flask, request, jsonify
from flask_cors import CORS
import psycopg2
import psycopg2.extras

from classifier import classify_complaint
from utils import priority_sort_key

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ---------------------------------------------------------------------------
# Database connection
# ---------------------------------------------------------------------------
DATABASE_URL = os.environ.get("DATABASE_URL")

def get_db():
    """Return a new psycopg2 connection."""
    conn = psycopg2.connect(DATABASE_URL)
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS complaints (
            id               SERIAL PRIMARY KEY,
            text             TEXT NOT NULL,
            category         VARCHAR(50) NOT NULL,
            priority         VARCHAR(20) NOT NULL,
            department       TEXT NOT NULL,
            priority_reason  TEXT NOT NULL,
            estimated_resolution_hours INTEGER NOT NULL,
            confidence_score FLOAT NOT NULL,
            keywords_detected TEXT NOT NULL,
            submitter_name   TEXT,
            submitter_email  TEXT,
            location         TEXT,
            status           VARCHAR(30) NOT NULL DEFAULT 'Open',
            created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
    """)
    conn.commit()
    cur.close()
    conn.close()
    print("[app] Database initialized.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def row_to_dict(row, columns):
    d = dict(zip(columns, row))
    if "keywords_detected" in d and isinstance(d["keywords_detected"], str):
        try:
            d["keywords_detected"] = json.loads(d["keywords_detected"])
        except Exception:
            d["keywords_detected"] = []
    if "created_at" in d and hasattr(d["created_at"], "isoformat"):
        d["created_at"] = d["created_at"].isoformat()
    return d


COLUMNS = [
    "id", "text", "category", "priority", "department", "priority_reason",
    "estimated_resolution_hours", "confidence_score", "keywords_detected",
    "submitter_name", "submitter_email", "location", "status", "created_at",
]

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/api/healthz")
def health_check():
    return jsonify({"status": "ok"})


@app.get("/api/complaints")
def list_complaints():
    category_filter = request.args.get("category")
    priority_filter = request.args.get("priority")

    conn = get_db()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    query = "SELECT * FROM complaints WHERE 1=1"
    params = []
    if category_filter:
        params.append(category_filter)
        query += f" AND category = %s"
    if priority_filter:
        params.append(priority_filter)
        query += f" AND priority = %s"

    cur.execute(query, params)
    rows = cur.fetchall()
    cur.close()
    conn.close()

    result = []
    for row in rows:
        d = dict(row)
        if isinstance(d.get("keywords_detected"), str):
            try:
                d["keywords_detected"] = json.loads(d["keywords_detected"])
            except Exception:
                d["keywords_detected"] = []
        if hasattr(d.get("created_at"), "isoformat"):
            d["created_at"] = d["created_at"].isoformat()
        result.append(d)

    # Sort by priority (High first), then created_at desc
    result.sort(key=lambda x: (priority_sort_key(x["priority"]), x.get("created_at", "") or ""), reverse=False)
    result.sort(key=lambda x: priority_sort_key(x["priority"]))

    return jsonify(result)


@app.post("/api/complaints")
def submit_complaint():
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Complaint text is required"}), 400

    submitter_name = data.get("submitter_name")
    submitter_email = data.get("submitter_email")
    location = data.get("location")

    # Run ML classification
    result = classify_complaint(text)

    conn = get_db()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute(
        """
        INSERT INTO complaints
            (text, category, priority, department, priority_reason,
             estimated_resolution_hours, confidence_score, keywords_detected,
             submitter_name, submitter_email, location, status)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'Open')
        RETURNING *
        """,
        (
            text,
            result["category"],
            result["priority"],
            result["department"],
            result["priority_reason"],
            result["estimated_resolution_hours"],
            result["category_confidence"],
            json.dumps(result["keywords_detected"]),
            submitter_name,
            submitter_email,
            location,
        ),
    )
    row = cur.fetchone()
    conn.commit()
    cur.close()
    conn.close()

    d = dict(row)
    if isinstance(d.get("keywords_detected"), str):
        try:
            d["keywords_detected"] = json.loads(d["keywords_detected"])
        except Exception:
            d["keywords_detected"] = []
    if hasattr(d.get("created_at"), "isoformat"):
        d["created_at"] = d["created_at"].isoformat()

    return jsonify(d), 201


@app.get("/api/complaints/stats")
def get_complaint_stats():
    conn = get_db()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    cur.execute("SELECT COUNT(*) AS total FROM complaints")
    total = cur.fetchone()["total"]

    cur.execute("""
        SELECT priority, COUNT(*) AS cnt
        FROM complaints GROUP BY priority
    """)
    priority_rows = cur.fetchall()
    by_priority = {"High": 0, "Medium": 0, "Low": 0}
    for r in priority_rows:
        by_priority[r["priority"]] = r["cnt"]

    cur.execute("""
        SELECT category, COUNT(*) AS cnt
        FROM complaints GROUP BY category
    """)
    cat_rows = cur.fetchall()
    by_category = {c: 0 for c in ["Electrical", "Plumbing", "Internet", "Maintenance", "Security"]}
    for r in cat_rows:
        by_category[r["category"]] = r["cnt"]

    cur.execute("""
        SELECT status, COUNT(*) AS cnt
        FROM complaints GROUP BY status
    """)
    status_rows = cur.fetchall()
    by_status = {"Open": 0, "In Progress": 0, "Resolved": 0}
    for r in status_rows:
        by_status[r["status"]] = r["cnt"]

    cur.execute("""
        SELECT AVG(estimated_resolution_hours) AS avg_hrs FROM complaints
    """)
    avg_row = cur.fetchone()
    avg_hours = float(avg_row["avg_hrs"] or 0)

    cur.execute("""
        SELECT * FROM complaints
        WHERE priority = 'High' AND status = 'Open'
        ORDER BY created_at DESC LIMIT 5
    """)
    recent_rows = cur.fetchall()
    recent_high = []
    for row in recent_rows:
        d = dict(row)
        if isinstance(d.get("keywords_detected"), str):
            try:
                d["keywords_detected"] = json.loads(d["keywords_detected"])
            except Exception:
                d["keywords_detected"] = []
        if hasattr(d.get("created_at"), "isoformat"):
            d["created_at"] = d["created_at"].isoformat()
        recent_high.append(d)

    cur.close()
    conn.close()

    return jsonify({
        "total": total,
        "by_priority": by_priority,
        "by_category": by_category,
        "by_status": by_status,
        "avg_resolution_hours": round(avg_hours, 1),
        "recent_high_priority": recent_high,
    })


@app.get("/api/complaints/<int:complaint_id>")
def get_complaint(complaint_id):
    conn = get_db()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute("SELECT * FROM complaints WHERE id = %s", (complaint_id,))
    row = cur.fetchone()
    cur.close()
    conn.close()
    if not row:
        return jsonify({"error": "Complaint not found"}), 404
    d = dict(row)
    if isinstance(d.get("keywords_detected"), str):
        try:
            d["keywords_detected"] = json.loads(d["keywords_detected"])
        except Exception:
            d["keywords_detected"] = []
    if hasattr(d.get("created_at"), "isoformat"):
        d["created_at"] = d["created_at"].isoformat()
    return jsonify(d)


@app.delete("/api/complaints/<int:complaint_id>")
def delete_complaint(complaint_id):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("DELETE FROM complaints WHERE id = %s RETURNING id", (complaint_id,))
    deleted = cur.fetchone()
    conn.commit()
    cur.close()
    conn.close()
    if not deleted:
        return jsonify({"error": "Complaint not found"}), 404
    return "", 204


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    init_db()
    port = int(os.environ.get("PORT", 8080))
    print(f"[app] Starting Flask server on port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)
