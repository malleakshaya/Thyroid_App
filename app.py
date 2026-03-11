import base64
import io
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from fpdf import FPDF
from flask import (
    Flask,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)

from predict import (
    batch_predict,
    factor_contributions,
    load_artifacts,
    plot_contribution_chart,
    plot_probability_chart,
    risk_level,
    run_inference,
)


ARTIFACTS_DIR = Path("artifacts")
OUTPUTS_DIR = Path("outputs")
UPLOADS_DIR = OUTPUTS_DIR / "uploads"


def ensure_dirs():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def create_pdf_report(title, patient_data, probabilities, risk, prob_chart, contrib_chart, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prob_img = output_path.parent / f"prob_{output_path.stem}.png"
    contrib_img = output_path.parent / f"contrib_{output_path.stem}.png"
    with open(prob_img, "wb") as f:
        f.write(base64.b64decode(prob_chart))
    with open(contrib_img, "wb") as f:
        f.write(base64.b64decode(contrib_chart))
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, title, ln=1)
    pdf.set_font("Arial", size=12)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=1)
    pdf.cell(0, 8, f"Risk Level: {risk}", ln=1)
    pdf.ln(4)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Patient Input", ln=1)
    pdf.set_font("Arial", size=11)
    for key, value in patient_data.items():
        pdf.cell(0, 7, f"{key}: {value}", ln=1)
    pdf.ln(4)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Probabilities", ln=1)
    pdf.set_font("Arial", size=11)
    for key, value in probabilities.items():
        pdf.cell(0, 7, f"{key}: {value:.3f}", ln=1)
    pdf.ln(4)
    pdf.image(str(prob_img), w=170)
    pdf.ln(4)
    pdf.image(str(contrib_img), w=170)
    pdf.output(str(output_path))
    prob_img.unlink(missing_ok=True)
    contrib_img.unlink(missing_ok=True)


app = Flask(__name__)
app.secret_key = os.environ.get("THYRO_SECRET", "thyrotrack_secret")
ensure_dirs()
model, pipeline = load_artifacts(ARTIFACTS_DIR)


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        if username == os.environ.get("THYRO_USER", "admin") and password == os.environ.get(
            "THYRO_PASS", "admin123"
        ):
            session["user"] = username
            return redirect(url_for("index"))
        error = "Invalid credentials."
    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


@app.route("/")
def index():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return redirect(url_for("login"))
    payload = {
        "Age": request.form.get("age"),
        "Gender": request.form.get("gender"),
        "TSH": request.form.get("tsh"),
        "T3": request.form.get("t3"),
        "T4": request.form.get("t4"),
        "Pregnancy_Status": request.form.get("pregnancy_status"),
        "Family_History": request.form.get("family_history"),
    }
    for key in ["Age", "TSH", "T3", "T4", "Family_History"]:
        value = payload.get(key)
        payload[key] = float(value) if value not in (None, "") else value
    probabilities = run_inference(model, pipeline, payload)
    risk = risk_level(probabilities)
    predicted, base_probs, contributions = factor_contributions(model, pipeline, payload)
    prob_chart = plot_probability_chart(base_probs)
    contrib_chart = plot_contribution_chart(contributions)
    report_name = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    report_path = OUTPUTS_DIR / report_name
    create_pdf_report("Thyroid Prediction Report", payload, base_probs, risk, prob_chart, contrib_chart, report_path)
    return render_template(
        "result.html",
        probabilities=base_probs,
        risk=risk,
        predicted=predicted,
        prob_chart=prob_chart,
        contrib_chart=contrib_chart,
        report_name=report_name,
    )


@app.route("/batch", methods=["GET", "POST"])
def batch():
    if "user" not in session:
        return redirect(url_for("login"))
    result_table = None
    download_csv = None
    download_pdf = None
    if request.method == "POST":
        file = request.files.get("file")
        if file:
            filename = f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            file_path = UPLOADS_DIR / filename
            file.save(file_path)
            df = pd.read_csv(file_path)
            results = batch_predict(model, pipeline, df)
            combined = pd.concat([df.reset_index(drop=True), results], axis=1)
            output_csv = OUTPUTS_DIR / f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            combined.to_csv(output_csv, index=False)
            download_csv = output_csv.name
            summary = results[["prediction", "risk_level"]].value_counts().reset_index(name="count")
            pdf_name = f"batch_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            pdf_path = OUTPUTS_DIR / pdf_name
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", "B", 14)
            pdf.cell(0, 10, "Batch Prediction Summary", ln=1)
            pdf.set_font("Arial", size=11)
            for _, row in summary.iterrows():
                pdf.cell(0, 7, f"{row['prediction']} - {row['risk_level']}: {row['count']}", ln=1)
            pdf.output(str(pdf_path))
            download_pdf = pdf_name
            result_table = combined.head(25).to_dict(orient="records")
    return render_template(
        "batch.html",
        result_table=result_table,
        download_csv=download_csv,
        download_pdf=download_pdf,
    )


@app.route("/download/<path:filename>")
def download_file(filename):
    return send_from_directory(OUTPUTS_DIR, filename, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)
