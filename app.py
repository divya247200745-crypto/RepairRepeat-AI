import os
import io
import sqlite3

from flask import send_file
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from xml.sax.saxutils import escape
from flask import Flask, render_template, request,send_file
import joblib
import pandas as pd
import sqlite3
from pathlib import Path

# =====================================
# 1. INITIALIZE FLASK APPLICATION
# =====================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "recurrence_model.pkl"
DATABASE_PATH = BASE_DIR / "database" / "repairrepeat.db"

# =====================================
# 2. LOAD TRAINED MACHINE LEARNING MODEL
# =====================================

model = joblib.load(MODEL_PATH)

print("Machine Learning model loaded successfully!")

# =====================================
# 3. CREATE SQLITE DATABASE
# =====================================

def create_database():

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DATABASE_PATH)

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            machine_age REAL,
            previous_repairs INTEGER,
            days_since_last_repair INTEGER,
            failure_frequency INTEGER,
            same_component_replaced INTEGER,
            repair_duration REAL,
            maintenance_quality REAL,
            failure_type TEXT,

            recurrence_probability REAL,
            risk_level TEXT,
            recommendation TEXT,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()

    print("Database ready successfully!")

# =====================================
# 4. SAVE PREDICTION INTO DATABASE
# =====================================

def save_prediction(data, probability, risk, recommendation):

    conn = sqlite3.connect(DATABASE_PATH)

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions (

            machine_age,
            previous_repairs,
            days_since_last_repair,
            failure_frequency,
            same_component_replaced,
            repair_duration,
            maintenance_quality,
            failure_type,

            recurrence_probability,
            risk_level,
            recommendation

        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

    """, (

        data["machine_age"],
        data["previous_repairs"],
        data["days_since_last_repair"],
        data["failure_frequency"],
        data["same_component_replaced"],
        data["repair_duration"],
        data["maintenance_quality"],
        data["failure_type"],

        probability,
        risk,
        recommendation

    ))

    conn.commit()
    conn.close()

# =====================================
# 5. HOME PAGE
# =====================================

@app.route("/")
def home():

    return render_template("index.html")

# =====================================
# PREDICTION HISTORY PAGE
# =====================================

@app.route("/history")
def history():

    conn = sqlite3.connect(DATABASE_PATH)

    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM predictions
        ORDER BY id DESC
    """)

    records = cursor.fetchall()

    conn.close()

    return render_template(
        "history.html",
        records=records
    )

# =====================================
# ANALYTICS DASHBOARD
# =====================================

@app.route("/analytics")
def analytics():

    conn = sqlite3.connect(DATABASE_PATH)

    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            COUNT(*),
            COALESCE(AVG(recurrence_probability), 0),
            SUM(CASE WHEN risk_level = 'High' THEN 1 ELSE 0 END),
            SUM(CASE WHEN risk_level = 'Medium' THEN 1 ELSE 0 END),
            SUM(CASE WHEN risk_level = 'Low' THEN 1 ELSE 0 END)
        FROM predictions
    """)

    result = cursor.fetchone()

    conn.close()

    total = result[0]
    average = round(result[1], 2)
    high = result[2] or 0
    medium = result[3] or 0
    low = result[4] or 0

    # Calculate percentages

    if total > 0:
        high_pct = round((high / total) * 100, 1)
        medium_pct = round((medium / total) * 100, 1)
        low_pct = round((low / total) * 100, 1)
    else:
        high_pct = 0
        medium_pct = 0
        low_pct = 0

    return render_template(
        "analytics.html",
        total=total,
        average=average,
        high=high,
        medium=medium,
        low=low,
        high_pct=high_pct,
        medium_pct=medium_pct,
        low_pct=low_pct
    )

# ==========================================
# PREVENTIVE MAINTENANCE ALERT SYSTEM
# ==========================================

@app.route("/alerts")
def alerts():

    conn = sqlite3.connect("database/repairrepeat.db")

    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            machine_age,
            previous_repairs,
            failure_type,
            recurrence_probability,
            risk_level,
            recommendation,
            created_at
        FROM predictions
        ORDER BY id DESC
    """)

    records = cursor.fetchall()

    conn.close()

    alert_records = []

    for record in records:

        probability = float(
            record["recurrence_probability"] or 0
        )

        if probability >= 75:

            status = "High"
            action = (
                "Immediate machine inspection and "
                "verification of repaired components."
            )

        elif probability >= 40:

            status = "Medium"
            action = (
                "Schedule preventive maintenance "
                "and monitor machine performance."
            )

        else:

            status = "Low"
            action = (
                "Continue regular maintenance "
                "and routine inspection."
            )

        alert_records.append({
            "id": record["id"],
            "machine_age": record["machine_age"],
            "failure_type": record["failure_type"],
            "probability": probability,
            "status": status,
            "action": action,
            "recommendation": record["recommendation"],
            "created_at": record["created_at"]
        })

    high_count = sum(
        1 for item in alert_records
        if item["status"] == "High"
    )

    medium_count = sum(
        1 for item in alert_records
        if item["status"] == "Medium"
    )

    low_count = sum(
        1 for item in alert_records
        if item["status"] == "Low"
    )

    return render_template(
        "alerts.html",
        records=alert_records,
        high=high_count,
        medium=medium_count,
        low=low_count,
        total=len(alert_records)
    )
# =====================================
# 6. MACHINE FAILURE PREDICTION
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Get machine information from website

        machine_age = float(request.form["machine_age"])

        previous_repairs = int(request.form["previous_repairs"])

        days_since = int(request.form["days_since"])

        frequency = int(request.form["frequency"])

        component = int(request.form["component"])

        duration = float(request.form["duration"])

        quality = float(request.form["quality"])

        failure_type = request.form["failure_type"]

        # =====================================
        # 7. VALIDATE MACHINE INFORMATION
        # =====================================

        if (
            machine_age < 0
            or previous_repairs < 0
            or days_since < 0
            or frequency < 0
            or duration < 0
            or quality < 0
            or quality > 10
            or component not in [0, 1]
        ):

            return "Invalid machine information.", 400

        # =====================================
        # 8. PREPARE INPUT FOR ML MODEL
        # =====================================

        input_data = pd.DataFrame([{

            "machine_age": machine_age,

            "previous_repairs": previous_repairs,

            "days_since_last_repair": days_since,

            "failure_frequency": frequency,

            "same_component_replaced": component,

            "repair_duration": duration,

            "maintenance_quality": quality,

            "failure_type": failure_type

        }])

        # =====================================
        # 9. PREDICT RECURRENCE PROBABILITY
        # =====================================

        probabilities = model.predict_proba(input_data)[0]

        classes = list(model.classes_)

        if 1 not in classes:
            raise ValueError("Positive recurrence class 1 not found in model.")

        probability = float(probabilities[classes.index(1)])

        risk_score = round(probability * 100)

        # =====================================
        # 10. CLASSIFY MACHINE RISK
        # =====================================

        if risk_score < 30:

            risk = "Low"

            recommendation = (
                "Continue regular machine monitoring."
            )

        elif risk_score < 70:

            risk = "Medium"

            recommendation = (
                "Schedule an additional machine inspection."
            )

        else:

            risk = "High"

            recommendation = (
                "Perform detailed repair verification "
                "and inspect related components."
            )

        # =====================================
        # 11. SAVE PREDICTION IN SQLITE
        # =====================================

        machine_data = {

            "machine_age": machine_age,

            "previous_repairs": previous_repairs,

            "days_since_last_repair": days_since,

            "failure_frequency": frequency,

            "same_component_replaced": component,

            "repair_duration": duration,

            "maintenance_quality": quality,

            "failure_type": failure_type

        }

        save_prediction(
            machine_data,
            probability * 100,
            risk,
            recommendation
        )

        # =====================================
        # 12. DISPLAY PREDICTION RESULTS
        # =====================================

        return render_template(

            "dashboard.html",

            risk_score=risk_score,

            risk=risk,

            recommendation=recommendation

        )

    except (ValueError, KeyError) as error:

        return f"Invalid input: {error}", 400

# =====================================
# 13. START FLASK APPLICATION
# =====================================
@app.route("/home")
def repairrepeat_home_page():
    return render_template("home.html")

@app.route("/reports")
def reports():
    return render_template("reports.html")
@app.route("/download-report")
def download_report():

    db_path = os.path.join(
        app.root_path, "database", "repairrepeat.db"
    )

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    records = conn.execute("""
        SELECT * FROM predictions
        ORDER BY created_at DESC
    """).fetchall()

    conn.close()

    pdf_buffer = io.BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4
    )

    styles = getSampleStyleSheet()

    story = []

    story.append(Paragraph(
        "RepairRepeat AI",
        styles["Title"]
    ))

    story.append(Paragraph(
        "Machine Repair Recurrence Prediction Report",
        styles["Heading2"]
    ))

    story.append(Spacer(1, 20))

    story.append(Paragraph(
        f"Total Predictions: {len(records)}",
        styles["Heading3"]
    ))

    story.append(Spacer(1, 15))

    if not records:
        story.append(Paragraph(
            "No prediction records available.",
            styles["BodyText"]
        ))

    for index, record in enumerate(records, start=1):

        story.append(Paragraph(
            f"Prediction {index}",
            styles["Heading2"]
        ))

        probability = record["recurrence_probability"]

        if probability is not None and float(probability) <= 1:
            probability = float(probability) * 100

        details = [
            ["Machine Age", f'{record["machine_age"]} years'],
            ["Previous Repairs", str(record["previous_repairs"])],
            ["Days Since Last Repair", str(record["days_since_last_repair"])],
            ["Failure Frequency", str(record["failure_frequency"])],
            ["Same Component Replaced", str(record["same_component_replaced"])],
            ["Repair Duration", f'{record["repair_duration"]} hours'],
            ["Maintenance Quality", str(record["maintenance_quality"])],
            ["Failure Type", str(record["failure_type"])],
            ["Recurrence Probability", f"{probability}%"],
            ["Risk Level", str(record["risk_level"])],
            ["AI Recommendation", str(record["recommendation"])],
            ["Prediction Date", str(record["created_at"])]
        ]

        safe_details = [
            [
                Paragraph(escape(str(row[0])), styles["BodyText"]),
                Paragraph(escape(str(row[1])), styles["BodyText"])
            ]
            for row in details
        ]

        table = Table(
            safe_details,
            colWidths=[160, 330]
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 7)
        ]))

        story.append(table)
        story.append(Spacer(1, 25))

    document.build(story)

    pdf_buffer.seek(0)

    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name="RepairRepeat_AI_Report.pdf",
        mimetype="application/pdf"
    )
if __name__ == "__main__":

    create_database()

    app.run(debug=True)