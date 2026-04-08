import json
import os
import re
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.linear_model import LogisticRegression

try:
    import google.generativeai as genai
except ImportError:
    genai = None


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "logistic_model.pkl"
DATASET_PATH = BASE_DIR / "student_scores.csv"
CONFUSION_MATRIX_PATH = BASE_DIR / "confusion_matrix.png"
README_PATH = BASE_DIR / "README.md"

app = Flask(__name__)


def train_model_from_dataset():
    if not DATASET_PATH.exists():
        return None

    df = pd.read_csv(DATASET_PATH)
    if not {"Exam_1_Score", "Exam_2_Score", "Admitted"}.issubset(df.columns):
        return None

    features = df[["Exam_1_Score", "Exam_2_Score"]]
    target = df["Admitted"].map({"Yes": 1, "No": 0})

    model = LogisticRegression()
    model.fit(features, target)
    joblib.dump(model, MODEL_PATH)
    return model


def load_model():
    if MODEL_PATH.exists():
        try:
            model = joblib.load(MODEL_PATH)
            sample = pd.DataFrame(
                [{"Exam_1_Score": 70.0, "Exam_2_Score": 70.0}]
            )
            model.predict(sample)
            model.predict_proba(sample)
            return model
        except Exception:
            pass

    return train_model_from_dataset()


ML_MODEL = load_model()


def read_api_key_from_readme():
    if not README_PATH.exists():
        return None

    content = README_PATH.read_text(encoding="utf-8", errors="ignore")
    match = re.search(r'GEMINI_API_KEY\s*=\s*"([^"]+)"', content)
    if match:
        return match.group(1).strip()
    return None


def configure_genai():
    api_key = os.getenv("GEMINI_API_KEY") or read_api_key_from_readme()
    if not api_key or genai is None:
        return None

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")
    genai.configure(api_key=api_key)
    generation_config = {
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 64,
        "max_output_tokens": 4096,
    }

    if not model_name.startswith("gemma-"):
        generation_config["response_mime_type"] = "application/json"

    return genai.GenerativeModel(
        model_name=model_name,
        generation_config=generation_config,
    )


GENAI_MODEL = configure_genai()


def read_dataset_summary():
    if not DATASET_PATH.exists():
        return {
            "available": False,
            "message": "Dataset file not found.",
        }

    df = pd.read_csv(DATASET_PATH)
    admitted_rate = (df["Admitted"].eq("Yes").mean() * 100) if "Admitted" in df else 0

    return {
        "available": True,
        "rows": int(len(df)),
        "exam_1_avg": round(float(df["Exam_1_Score"].mean()), 2),
        "exam_2_avg": round(float(df["Exam_2_Score"].mean()), 2),
        "admitted_rate": round(float(admitted_rate), 2),
        "has_confusion_matrix": CONFUSION_MATRIX_PATH.exists(),
    }


DATASET_SUMMARY = read_dataset_summary()


def extract_json_payload(raw_text):
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        fenced_match = re.search(r"```json\s*(\{[\s\S]*?\})\s*```", raw_text, re.IGNORECASE)
        if fenced_match:
            return json.loads(fenced_match.group(1))

        match = re.search(r"\{[\s\S]*\}", raw_text)
        if not match:
            raise ValueError("Invalid JSON returned from AI response.")
        candidate = match.group()

        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        candidate = re.sub(r"[\x00-\x1f]", "", candidate)
        return json.loads(candidate)


@app.route("/")
def index():
    return render_template(
        "index.html",
        dataset_summary=DATASET_SUMMARY,
        ai_enabled=GENAI_MODEL is not None,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if ML_MODEL is None:
        return jsonify(
            {
                "error": True,
                "message": "ML model file is missing. Add logistic_model.pkl or retrain the model.",
            }
        ), 500

    data = request.get_json(silent=True) or {}
    try:
        exam_1_score = float(data.get("exam_1_score", ""))
        exam_2_score = float(data.get("exam_2_score", ""))
    except (TypeError, ValueError):
        return jsonify(
            {
                "error": True,
                "message": "Please enter valid numeric values for both exam scores.",
            }
        ), 400

    input_data = pd.DataFrame(
        [{"Exam_1_Score": exam_1_score, "Exam_2_Score": exam_2_score}]
    )
    prediction = int(ML_MODEL.predict(input_data)[0])
    probability = float(ML_MODEL.predict_proba(input_data)[0][1])

    if prediction == 1:
        decision = "Admitted"
        confidence = probability
        summary = "The logistic regression model predicts a positive admission outcome."
    else:
        decision = "Not Admitted"
        confidence = 1 - probability
        summary = "The logistic regression model predicts the current score pair is below the admission threshold."

    return jsonify(
        {
            "error": False,
            "decision": decision,
            "admission_probability": round(probability * 100, 2),
            "confidence": round(confidence * 100, 2),
            "summary": summary,
        }
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    if GENAI_MODEL is None:
        return jsonify(
            {
                "error": True,
                "message": "AI counseling is not configured yet. Set GEMINI_API_KEY to enable this feature.",
            }
        ), 503

    data = request.get_json(silent=True) or {}
    student_name = data.get("name", "Student")
    marks = data.get("marks", "N/A")
    entrance_score = data.get("entrance_score", "N/A")
    category = data.get("category", "General")
    stream = data.get("stream", "Not specified")
    budget = data.get("budget", "Not specified")
    location = data.get("location", "Any")
    target_college = data.get("target_college", "No specific college")

    prompt = f"""
    Act as an elite admission counselor named Nexus Admission.
    Analyze the profile for {student_name}.

    Student profile:
    - Class 12 Marks: {marks}%
    - Entrance Score: {entrance_score}
    - Category: {category}
    - Preferred Stream: {stream}
    - Annual Budget: {budget}
    - Preferred Location: {location}
    - Target College: {target_college}

    STRICT OUTPUT RULES:
    1. Return exactly 7 to 8 colleges if possible.
    2. For each college include:
       - college_name
       - eligibility_status (Yes/No)
       - admission_chances (High/Medium/Low)
       - criteria
       - fees_structure
       - how_to_apply
       - official_link
       - why_not_eligible
       - improvement_plan
    3. Never use "N/A" in why_not_eligible. If eligible, explain the student's strength.
    4. Keep fees in INR and say whether they are annual, semester-wise, or total program fees.
    5. Return only valid JSON in this structure.
    6. Do not add markdown, code fences, notes, explanation text, or any text before or after the JSON.
    7. Ensure all property names and string values use double quotes.
    {{
      "colleges": [
        {{
          "college_name": "Name",
          "eligibility_status": "Yes",
          "admission_chances": "High",
          "criteria": "Brief cutoff info",
          "fees_structure": "INR amount",
          "how_to_apply": "Step 1... Step 2...",
          "official_link": "https://...",
          "why_not_eligible": "Explanation",
          "improvement_plan": "Action point"
        }}
      ]
    }}
    """

    try:
        response = GENAI_MODEL.generate_content(prompt)
        if not response or not getattr(response, "text", "").strip():
            raise ValueError("Empty response from AI model.")

        clean_data = extract_json_payload(response.text.strip())
        if not isinstance(clean_data, dict) or "colleges" not in clean_data:
            raise ValueError("AI response did not include the expected 'colleges' JSON structure.")
        return jsonify(clean_data)
    except Exception as exc:
        return jsonify({"error": True, "message": f"AI Error: {exc}"}), 500


@app.route("/api/summary")
def summary():
    return jsonify(
        {
            "error": False,
            "dataset_summary": DATASET_SUMMARY,
            "ai_enabled": GENAI_MODEL is not None,
            "model_available": ML_MODEL is not None,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
