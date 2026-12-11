import io
import json
from flask import Flask, render_template, request, send_file, redirect, url_for
import joblib
import pandas as pd

app = Flask(__name__)

with open("model_comparison.json", "r") as f:
    model_comparison = json.load(f)

MODELS = {
    m["key"]: {
        "name": m["name"],
        "accuracy": m["accuracy"],
        "f1": m["f1"],
        "estimator": joblib.load(f"models/{m['key']}.pkl"),
    }
    for m in model_comparison
}

DEFAULT_MODEL_KEY = model_comparison[0]["key"]
FEATURES = ["Attendance", "Assignments", "Previous_Scores"]

prediction_history = []
latest_bulk_df = None


def build_recommendation(att, asg, prev, risk_level):
    weak_areas = []
    if att < 75:
        weak_areas.append("low attendance")
    if asg < 70:
        weak_areas.append("assignment gaps")
    if prev < 65:
        weak_areas.append("prior exam backlog")

    if risk_level == "High Risk":
        focus = ", ".join(weak_areas) if weak_areas else "overall academic metrics"
        return f"Immediate mentor intervention needed ({focus}); schedule weekly check-ins."
    elif risk_level == "Medium Risk":
        focus = ", ".join(weak_areas) if weak_areas else "consistency"
        return f"Monitor progress bi-weekly; target {focus} before finals."
    return "On track; maintain regular attendance, timely assignments, and revision."


def compute_risk_index(att, asg, prev):
    weighted_strength = 0.35 * att + 0.35 * asg + 0.30 * prev
    return round(max(0.0, min(100.0, 100.0 - weighted_strength)), 1)


def summarize_history(records):
    total = len(records)
    low = sum(1 for r in records if r["Risk_Level"] == "Low Risk")
    medium = sum(1 for r in records if r["Risk_Level"] == "Medium Risk")
    high = sum(1 for r in records if r["Risk_Level"] == "High Risk")
    avg_risk = round(sum(r["Risk_Index"] for r in records) / total, 1) if total else 0.0
    return {
        "total": total,
        "low": low,
        "medium": medium,
        "high": high,
        "avg_risk": avg_risk,
    }


def render_dashboard(
    selected_model=DEFAULT_MODEL_KEY,
    single_result=None,
    form_data=None,
    error_msg=None,
    info_msg=None,
    risk_filter="All",
    search_query="",
):
    form_data = form_data or {}
    q = (search_query or "").strip().lower()

    filtered = []
    for r in reversed(prediction_history):
        matches_risk = (risk_filter == "All") or (r["Risk_Level"] == risk_filter)
        matches_name = (not q) or (q in str(r["Student"]).lower()) or (q in str(r["Model"]).lower())
        if matches_risk and matches_name:
            filtered.append(r)

    stats = summarize_history(prediction_history)
    return render_template(
        "index.html",
        stats=stats,
        records=filtered[:50],
        model_comparison=model_comparison,
        selected_model=selected_model,
        single_result=single_result,
        form_data=form_data,
        error_msg=error_msg,
        info_msg=info_msg,
        risk_filter=risk_filter,
        search_query=search_query,
        has_bulk_download=(latest_bulk_df is not None),
    )


@app.route("/", methods=["GET"])
def dashboard():
    risk_filter = request.args.get("risk", "All")
    search_query = request.args.get("q", "")
    return render_dashboard(risk_filter=risk_filter, search_query=search_query)


@app.route("/clear-history", methods=["POST"])
def clear_history():
    global prediction_history, latest_bulk_df
    prediction_history = []
    latest_bulk_df = None
    return redirect(url_for("dashboard"))


@app.route("/predict-single", methods=["POST"])
def predict_single():
    global prediction_history
    error_msg = None
    single_result = None

    model_key = request.form.get("model_key", DEFAULT_MODEL_KEY)
    if model_key not in MODELS:
        model_key = DEFAULT_MODEL_KEY

    name = request.form.get("student_name", "").strip() or f"Student #{len(prediction_history) + 1}"
    form_data = {
        "student_name": name,
        "attendance": request.form.get("attendance", ""),
        "assignments": request.form.get("assignments", ""),
        "previous_scores": request.form.get("previous_scores", ""),
    }

    try:
        att = float(form_data["attendance"])
        asg = float(form_data["assignments"])
        prev = float(form_data["previous_scores"])

        if not (0 <= att <= 100 and 0 <= asg <= 100 and 0 <= prev <= 100):
            raise ValueError("Out of range")

        row_df = pd.DataFrame([[att, asg, prev]], columns=FEATURES)
        clf = MODELS[model_key]["estimator"]
        pred = clf.predict(row_df)[0]
        probs = clf.predict_proba(row_df)[0]
        confidence = round(float(max(probs)) * 100, 1)
        risk_idx = compute_risk_index(att, asg, prev)
        advice = build_recommendation(att, asg, prev, pred)

        record = {
            "Student": name,
            "Attendance": att,
            "Assignments": asg,
            "Previous_Scores": prev,
            "Model": MODELS[model_key]["name"],
            "Risk_Level": pred,
            "Risk_Index": risk_idx,
            "Confidence": f"{confidence}%",
            "Advice": advice,
        }
        prediction_history.append(record)
        single_result = record
    except ValueError:
        error_msg = "Please enter valid numeric values between 0 and 100 for Attendance, Assignments, and Previous Academic Records."

    return render_dashboard(
        selected_model=model_key,
        single_result=single_result,
        form_data=form_data,
        error_msg=error_msg,
    )


@app.route("/predict-bulk", methods=["POST"])
def predict_bulk():
    global prediction_history, latest_bulk_df
    error_msg = None
    info_msg = None

    model_key = request.form.get("model_key", DEFAULT_MODEL_KEY)
    if model_key not in MODELS:
        model_key = DEFAULT_MODEL_KEY

    file = request.files.get("csv_file")
    if not file or file.filename == "":
        error_msg = "Please choose a CSV file to upload."
    else:
        try:
            df = pd.read_csv(file)
            missing_cols = [c for c in FEATURES if c not in df.columns]
            if missing_cols:
                error_msg = f"CSV is missing required columns: {', '.join(missing_cols)}"
            else:
                clean_df = df[FEATURES].apply(pd.to_numeric, errors="coerce").dropna()
                if clean_df.empty:
                    error_msg = "No valid numeric rows found in the uploaded CSV."
                else:
                    clf = MODELS[model_key]["estimator"]
                    preds = clf.predict(clean_df)
                    probs = clf.predict_proba(clean_df)
                    confs = [f"{round(float(max(p)) * 100, 1)}%" for p in probs]
                    risk_indices = [
                        compute_risk_index(float(r["Attendance"]), float(r["Assignments"]), float(r["Previous_Scores"]))
                        for _, r in clean_df.iterrows()
                    ]
                    advices = [
                        build_recommendation(float(r["Attendance"]), float(r["Assignments"]), float(r["Previous_Scores"]), p)
                        for (_, r), p in zip(clean_df.iterrows(), preds)
                    ]

                    result_df = df.loc[clean_df.index].copy()
                    result_df["Model_Used"] = MODELS[model_key]["name"]
                    result_df["Risk_Level"] = preds
                    result_df["Risk_Index"] = risk_indices
                    result_df["Confidence"] = confs
                    result_df["Recommended_Action"] = advices
                    latest_bulk_df = result_df

                    name_col = next(
                        (c for c in ["Student_Name", "Name", "Student", "Student_ID", "ID"] if c in result_df.columns),
                        None,
                    )

                    for idx, r in result_df.iterrows():
                        student_label = str(r[name_col]) if name_col else f"Row {idx + 1}"
                        prediction_history.append({
                            "Student": student_label,
                            "Attendance": r["Attendance"],
                            "Assignments": r["Assignments"],
                            "Previous_Scores": r["Previous_Scores"],
                            "Model": MODELS[model_key]["name"],
                            "Risk_Level": r["Risk_Level"],
                            "Risk_Index": r["Risk_Index"],
                            "Confidence": r["Confidence"],
                            "Advice": r["Recommended_Action"],
                        })
                    info_msg = f"Successfully evaluated {len(result_df)} student records using {MODELS[model_key]['name']}."
        except Exception as exc:
            error_msg = f"Could not process CSV file: {exc}"

    return render_dashboard(
        selected_model=model_key,
        error_msg=error_msg,
        info_msg=info_msg,
    )


@app.route("/download-predictions", methods=["GET"])
def download_predictions():
    if latest_bulk_df is None:
        return "No bulk predictions available yet.", 404
    buf = io.StringIO()
    latest_bulk_df.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(
        io.BytesIO(buf.getvalue().encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="student_risk_predictions.csv",
    )


@app.route("/download-sample-csv", methods=["GET"])
def download_sample_csv():
    sample = (
        "Student_Name,Attendance,Assignments,Previous_Scores\n"
        "Aarav Sharma,94,90,88\n"
        "Ananya Nair,88,85,82\n"
        "Arshad Khan,78,75,72\n"
        "Rohan Verma,62,58,60\n"
        "Kabir Das,46,42,45\n"
    )
    return send_file(
        io.BytesIO(sample.encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="sample_student_records.csv",
    )


if __name__ == "__main__":
    app.run(debug=True)