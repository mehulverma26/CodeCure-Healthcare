import os
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# --- PHQ-9 Logic ---

def map_severity_label(phq_sum):
    # 0–4 minimal, 5–9 mild, 10–14 moderate, 15–19 mod-severe, 20–27 severe
    if phq_sum < 5:
        return 0
    elif phq_sum < 10:
        return 1
    elif phq_sum < 15:
        return 2
    elif phq_sum < 20:
        return 3
    else:
        return 4

SEVERITY_MAP = {
    0: "Minimal Depression",
    1: "Mild Depression",
    2: "Moderate Depression",
    3: "Moderately Severe Depression",
    4: "Severe Depression",
}

RECOMMENDATION_MESSAGES = {
    0: {
        "message": "Your scores suggest minimal depressive symptoms. Continue monitoring your mental wellness.",
        "search_context": "mental health support groups or wellness centers",
    },
    1: {
        "message": "Your scores suggest mild depressive symptoms. Consider self-help strategies, lifestyle changes, or speaking to a counselor.",
        "search_context": "licensed therapist or counselor",
    },
    2: {
        "message": "Your scores suggest moderate depressive symptoms. It is strongly recommended to consult a mental health professional (therapist or psychiatrist).",
        "search_context": "licensed therapist or psychiatrist",
    },
    3: {
        "message": "Your scores suggest moderately severe symptoms. Immediate consultation with a licensed mental health professional or primary care physician is highly recommended.",
        "search_context": "psychiatrist specializing in severe depression",
    },
    4: {
        "message": "Your scores suggest severe depressive symptoms. Please seek professional help (psychiatrist or emergency services) immediately.",
        "search_context": "psychiatrist or emergency mental health services",
    },
}

# --- Flask Routes ---

@app.route("/")
def home():
    """Renders the main survey page."""
    return render_template("index.html")


@app.route("/api/predict_severity", methods=["POST"])
def predict_severity():
    """
    Receives PHQ-9 scores and User Details from the frontend.
    Calculates the sum and determines the severity stage.
    """
    data = request.json

    # Extract user details (optional for logic, but good for logging/personalization)
    user_name = data.get("name", "User")
    user_age = data.get("age")
    user_gender = data.get("gender")

    # Check if all 9 PHQ scores are present and valid
    try:
        phq_sum = sum(int(data.get(f"phq{i}", 0)) for i in range(1, 10))
    except ValueError:
        return (
            jsonify({"error": "Invalid data format. All PHQ scores must be integers."}),
            400,
        )

    # 1. Determine severity label
    severity_label_int = map_severity_label(phq_sum)
    severity_text = SEVERITY_MAP.get(severity_label_int)

    # 2. Determine risk level
    is_high_risk = severity_label_int >= 3
    risk_label = "HIGH RISK" if is_high_risk else "LOW TO MODERATE RISK"

    # 3. Get recommendation details
    recommendation = RECOMMENDATION_MESSAGES.get(severity_label_int)

    # Construct response
    response = {
        "greeting": f"Hi {user_name}",
        "phq_sum": phq_sum,
        "severity_text": severity_text,
        "risk_label": risk_label,
        "recommendation_message": recommendation["message"],
        "search_context": recommendation["search_context"],
        # Echoing back details if needed for confirmation
        "user_details": {
            "name": user_name,
            "age": user_age,
            "gender": user_gender
        }
    }

    return jsonify(response)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)