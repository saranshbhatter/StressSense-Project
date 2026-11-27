import streamlit as st
from datetime import date, datetime
import sqlite3
import hashlib
import hmac
import secrets
import json
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

try:
    from recommendations import generate_seven_day_plan
except ImportError:
    generate_seven_day_plan = None

st.set_page_config(
    page_title="StressSense | Wellbeing Companion",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------- Styling ----------
st.markdown(
    """
    <style>
    /* Main application */
    .stApp {
        background: #F6F8FC !important;
        color: #183153 !important;
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
        max-width: 1250px;
    }

    /* Make main page text readable */
    [data-testid="stAppViewContainer"] .main,
    [data-testid="stAppViewContainer"] .main p,
    [data-testid="stAppViewContainer"] .main label,
    [data-testid="stAppViewContainer"] .main li,
    [data-testid="stAppViewContainer"] .main h1,
    [data-testid="stAppViewContainer"] .main h2,
    [data-testid="stAppViewContainer"] .main h3,
    [data-testid="stAppViewContainer"] .main h4,
    [data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] {
        color: #183153;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #FFFFFF !important;
        border-right: 1px solid #E5EAF3;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #183153 !important;
        opacity: 1 !important;
    }

    /* Sidebar navigation: Dashboard, Assessment, Results, etc. */
    [data-testid="stSidebar"] [role="radiogroup"] label {
        color: #183153 !important;
        opacity: 1 !important;
        font-weight: 600 !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label p,
    [data-testid="stSidebar"] [role="radiogroup"] label div {
        color: #183153 !important;
    }

    /* Sidebar input fields */
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] textarea {
        color: #183153 !important;
        background: #FFFFFF !important;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: #FFFFFF !important;
        border-color: #D5DFED !important;
        color: #183153 !important;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] span {
        color: #183153 !important;
    }

    /* Brand */
    .brand {
        font-size: 1.55rem;
        font-weight: 800;
        color: #183153 !important;
        letter-spacing: -0.4px;
    }

    .muted {
        color: #64748B !important;
        font-size: 0.92rem;
    }

    /* Dashboard welcome banner */
    .hero {
        padding: 1.5rem 1.7rem;
        border-radius: 20px;
        background: linear-gradient(
            120deg,
            #EAF1FF 0%,
            #F0F8FF 55%,
            #E8FAF5 100%
        );
        border: 1px solid #DCE7F7;
        margin-bottom: 1rem;
    }

    .hero h1 {
        color: #183153 !important;
        margin: 0 0 .4rem 0;
        font-size: 2rem;
    }

    .hero p {
        color: #52657E !important;
        margin: 0;
        font-size: 1rem;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E5EAF3;
        padding: 1rem;
        border-radius: 16px;
    }

    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
        color: #183153 !important;
    }

    /* Buttons */
    div.stButton > button,
    div.stFormSubmitButton > button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 2.6rem;
    }

    /* Information card */
    .section-note {
        background: #FFFFFF;
        padding: .9rem 1rem;
        border-radius: 12px;
        border: 1px solid #E5EAF3;
        color: #52657E !important;
    }

    /* Keep secondary text readable */
    [data-testid="stCaptionContainer"] {
        color: #64748B !important;
    }

    /* Main page title and headings */
    h1, h2, h3, h4 {
        color: #183153 !important;
    }


    /* FIX: ensure all main-page form labels are readable */
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"],
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] *,
    [data-testid="stAppViewContainer"] .stSlider label,
    [data-testid="stAppViewContainer"] .stNumberInput label,
    [data-testid="stAppViewContainer"] .stSelectbox label,
    [data-testid="stAppViewContainer"] .stTextInput label,
    [data-testid="stAppViewContainer"] .stTextArea label,
    [data-testid="stAppViewContainer"] .stRadio label,
    [data-testid="stAppViewContainer"] .stCheckbox label,
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] {
        color: #183153 !important;
        opacity: 1 !important;
    }

    /* Streamlit slider values and help text */
    [data-testid="stAppViewContainer"] [data-testid="stSlider"] *,
    [data-testid="stAppViewContainer"] [data-testid="stNumberInput"] *,
    [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] * {
        --text-color: #183153;
    }
    [data-testid="stAppViewContainer"] [data-testid="stSlider"] [data-testid="stMarkdownContainer"] {
        color: #183153 !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Local account database and security helpers ----------
DB_PATH = Path("data/stresssense_users.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_db():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    """Create the account table and ensure the normalized assessment schema exists."""
    with get_db() as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            display_name TEXT NOT NULL,
            user_type TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS assessments (
            assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            assessment_date TEXT NOT NULL,
            answers_json TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS predictions (
            prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            assessment_id INTEGER NOT NULL UNIQUE,
            stress_level TEXT NOT NULL CHECK(stress_level IN ('Low','Moderate','High')),
            probabilities_json TEXT,
            explanation_json TEXT,
            FOREIGN KEY(assessment_id) REFERENCES assessments(assessment_id)
        )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS recommendations (
            recommendation_id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER NOT NULL,
            day_number INTEGER NOT NULL CHECK(day_number BETWEEN 1 AND 7),
            recommendation_text TEXT NOT NULL,
            is_completed INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY(prediction_id) REFERENCES predictions(prediction_id)
        )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS feedback (
            feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
            assessment_id INTEGER NOT NULL UNIQUE,
            rating INTEGER,
            feedback_text TEXT,
            submitted_at TEXT,
            FOREIGN KEY(assessment_id) REFERENCES assessments(assessment_id)
        )""")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_assessments_user_date "
            "ON assessments(user_id, assessment_date DESC)"
        )


def hash_password(password, salt_hex=None):
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 310000)
    return digest.hex(), salt.hex()


def create_account(email, password, display_name, user_type):
    email = email.strip().lower()
    password_hash, salt = hash_password(password)
    try:
        with get_db() as connection:
            cursor = connection.execute(
                "INSERT INTO users(email,password_hash,salt,display_name,user_type,created_at) VALUES(?,?,?,?,?,?)",
                (email, password_hash, salt, display_name.strip(), user_type, datetime.now().isoformat(timespec="seconds")),
            )
            return cursor.lastrowid, None
    except sqlite3.IntegrityError:
        return None, "An account with this email already exists. Please log in."


def authenticate_user(email, password):
    with get_db() as connection:
        user = connection.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
    if user is None:
        return None
    calculated_hash, _ = hash_password(password, user["salt"])
    if not hmac.compare_digest(calculated_hash, user["password_hash"]):
        return None
    return dict(user)


def _load_assessment_record(connection, assessment_id, user_id=None):
    query = """
        SELECT a.assessment_id, a.user_id, a.assessment_date, a.answers_json,
               p.prediction_id, p.stress_level AS prediction, p.probabilities_json
        FROM assessments a
        LEFT JOIN predictions p ON p.assessment_id = a.assessment_id
        WHERE a.assessment_id = ?
    """
    params = [assessment_id]
    if user_id is not None:
        query += " AND a.user_id = ?"
        params.append(user_id)
    row = connection.execute(query, params).fetchone()
    if row is None:
        return None
    record = dict(row)
    if record["prediction_id"] is not None:
        recs = connection.execute(
            "SELECT day_number, recommendation_text, is_completed "
            "FROM recommendations WHERE prediction_id = ? ORDER BY day_number",
            (record["prediction_id"],)
        ).fetchall()
        record["recommendations"] = [dict(r) for r in recs]
        record["completed_json"] = json.dumps([
            r["recommendation_text"] for r in recs if r["is_completed"]
        ])
    else:
        record["recommendations"] = []
        record["completed_json"] = "[]"
    feedback = connection.execute(
        "SELECT rating, feedback_text FROM feedback WHERE assessment_id = ?",
        (assessment_id,)
    ).fetchone()
    record["feedback_rating"] = feedback["rating"] if feedback else None
    record["feedback_text"] = feedback["feedback_text"] if feedback else ""
    return record


def load_latest_assessment(user_id):
    with get_db() as connection:
        row = connection.execute(
            "SELECT assessment_id FROM assessments WHERE user_id = ? "
            "ORDER BY assessment_date DESC, assessment_id DESC LIMIT 1",
            (user_id,)
        ).fetchone()
        return _load_assessment_record(connection, row["assessment_id"], user_id) if row else None


def load_assessment_history(user_id):
    with get_db() as connection:
        rows = connection.execute(
            """SELECT a.assessment_id, a.assessment_date, p.stress_level
               FROM assessments a
               LEFT JOIN predictions p ON p.assessment_id = a.assessment_id
               WHERE a.user_id = ?
               ORDER BY a.assessment_date DESC, a.assessment_id DESC""",
            (user_id,)
        ).fetchall()
    return [dict(row) for row in rows]


def save_assessment(user_id, answers, prediction, probabilities, plan):
    now = datetime.now().isoformat(timespec="seconds")
    with get_db() as connection:
        cursor = connection.execute(
            "INSERT INTO assessments(user_id, assessment_date, answers_json) VALUES(?,?,?)",
            (user_id, now, json.dumps(answers))
        )
        assessment_id = cursor.lastrowid
        cursor = connection.execute(
            """INSERT INTO predictions(assessment_id, stress_level, probabilities_json, explanation_json)
               VALUES(?,?,?,?)""",
            (assessment_id, prediction,
             json.dumps(probabilities) if probabilities is not None else None,
             json.dumps({}))
        )
        prediction_id = cursor.lastrowid
        daily_items = (plan or {}).get("seven_day_plan", [])
        for item in daily_items[:7]:
            connection.execute(
                """INSERT INTO recommendations
                   (prediction_id, day_number, recommendation_text, is_completed)
                   VALUES(?,?,?,0)""",
                (prediction_id, int(item.get("day", 0)), str(item.get("focus", "")))
            )
    return assessment_id


def update_latest_assessment(user_id, completed=None, feedback_rating=None, feedback_text=None):
    with get_db() as connection:
        row = connection.execute(
            "SELECT assessment_id FROM assessments WHERE user_id = ? "
            "ORDER BY assessment_date DESC, assessment_id DESC LIMIT 1",
            (user_id,)
        ).fetchone()
        if row is None:
            return
        assessment_id = row["assessment_id"]
        if completed is not None:
            prediction = connection.execute(
                "SELECT prediction_id FROM predictions WHERE assessment_id = ?",
                (assessment_id,)
            ).fetchone()
            if prediction:
                connection.execute(
                    "UPDATE recommendations SET is_completed = 0 WHERE prediction_id = ?",
                    (prediction["prediction_id"],)
                )
                for day in connection.execute(
                    "SELECT recommendation_id, recommendation_text FROM recommendations "
                    "WHERE prediction_id = ?", (prediction["prediction_id"],)
                ).fetchall():
                    connection.execute(
                        "UPDATE recommendations SET is_completed = ? WHERE recommendation_id = ?",
                        (1 if day["recommendation_text"] in completed else 0, day["recommendation_id"])
                    )
        if feedback_rating is not None or feedback_text is not None:
            connection.execute(
                """INSERT INTO feedback(assessment_id, rating, feedback_text, submitted_at)
                   VALUES(?,?,?,?)
                   ON CONFLICT(assessment_id) DO UPDATE SET
                     rating=excluded.rating,
                     feedback_text=excluded.feedback_text,
                     submitted_at=excluded.submitted_at""",
                (assessment_id, feedback_rating, feedback_text or "",
                 datetime.now().isoformat(timespec="seconds"))
            )


def update_user_profile(user_id, display_name, user_type):
    with get_db() as connection:
        connection.execute("UPDATE users SET display_name = ?, user_type = ? WHERE id = ?",
                           (display_name.strip(), user_type, user_id))


def build_pdf_report(user_name, user_type, answers, prediction, probabilities, plan, completed, positive_factors=None, negative_factors=None):
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    except ImportError as exc:
        raise RuntimeError("PDF support needs ReportLab. Install it with: python -m pip install reportlab") from exc

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=16*mm, bottomMargin=16*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallNote", parent=styles["BodyText"], fontSize=8, leading=11,
                              textColor=colors.HexColor("#52657E")))
    story = [Paragraph("StressSense - Personal Wellbeing Report", styles["Title"]),
             Paragraph(f"Prepared for: {user_name} | User type: {user_type}", styles["Normal"]),
             Paragraph(f"Report date: {date.today().isoformat()}", styles["Normal"]), Spacer(1, 10)]
    story += [Paragraph("Stress prediction", styles["Heading2"]),
              Paragraph(f"Predicted category: <b>{prediction}</b>", styles["BodyText"]), Spacer(1, 6)]
    if probabilities:
        story.append(Paragraph("Model class probabilities: " + "; ".join(
            f"{k}: {float(v):.1%}" for k, v in probabilities.items()), styles["BodyText"]))
    if positive_factors is not None and negative_factors is not None:
        story += [Spacer(1, 6), Paragraph("Model explanation: contributing features", styles["Heading3"])]
        story.append(Paragraph("Positive and negative coefficients show model associations for the predicted class; they are not causal effects.", styles["SmallNote"]))
        factor_rows = [["Feature", "Coefficient", "Direction"]]
        for _, row in positive_factors.iterrows():
            factor_rows.append([str(row["feature"]), f"{float(row['coefficient']):.3f}", "Positive"])
        for _, row in negative_factors.iterrows():
            factor_rows.append([str(row["feature"]), f"{float(row['coefficient']):.3f}", "Negative"])
        factor_table = Table(factor_rows, colWidths=[95*mm, 35*mm, 40*mm], repeatRows=1)
        factor_table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#EAF1FF")),
                                          ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#D5DFED")),
                                          ("PADDING", (0,0), (-1,-1), 5)]))
        story.append(factor_table)
    story += [Spacer(1, 8), Paragraph("Assessment responses", styles["Heading2"])]
    labels = {
        "role":"User type", "age":"Age", "gender":"Gender", "sleep_hours":"Sleep hours/night",
        "exercise_sessions_per_week":"Exercise sessions/week", "screen_time_hours":"Screen time hours/day",
        "social_media_hours":"Social media hours/day", "social_support":"Social support (1-5)",
        "anxiety_rating":"Anxiety / overwhelmed rating (1-10)", "peer_pressure":"Peer/social pressure (1-5)",
        "financial_stress":"Financial stress (1-5)", "health_concern":"Health concern (1-5)",
        "study_work_hours":"Study/work hours/day", "deadlines_or_exams_next_week":"Deadlines/exams next week",
        "responsibility_load":"Responsibility load (1-5)"
    }
    table_data = [["Assessment field", "Response"]]
    for key, label in labels.items():
        if key in answers:
            table_data.append([label, str(answers[key])])
    table = Table(table_data, colWidths=[85*mm, 85*mm], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#EAF1FF")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.HexColor("#183153")),
        ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#D5DFED")),
        ("PADDING", (0,0), (-1,-1), 6),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
    ]))
    story += [table, Spacer(1, 10)]
    if plan:
        story.append(Paragraph("Personalized seven-day wellbeing plan", styles["Heading2"]))
        story.append(Paragraph(plan.get("overall_focus", ""), styles["BodyText"]))
        if plan.get("personalized_tips"):
            story.append(Paragraph("Personalized suggestions", styles["Heading3"]))
            for tip in plan["personalized_tips"]:
                story.append(Paragraph("• " + tip, styles["BodyText"]))
        story.append(Paragraph("Daily activities", styles["Heading3"]))
        for item in plan.get("seven_day_plan", []):
            mark = "Completed" if item.get("focus") in completed else "Not marked complete"
            story.append(Paragraph(f"Day {item.get('day')}: {item.get('focus')} ({mark})", styles["BodyText"]))
    story += [Spacer(1, 10), Paragraph("Important note", styles["Heading2"]),
              Paragraph("StressSense provides general wellbeing information, not a medical diagnosis or substitute for professional care. This model was trained on synthetic data; its predictions have not been validated for real-world or clinical use.", styles["SmallNote"])]
    doc.build(story)
    return buffer.getvalue()


initialize_database()

if st.session_state.get("authenticated", False):
    # ---------- Temporary prototype state ----------
    if "profile_name" not in st.session_state:
        st.session_state.profile_name = ""
    if "user_type" not in st.session_state:
        st.session_state.user_type = "Student"
    if "assessment_submitted" not in st.session_state:
        st.session_state.assessment_submitted = False
    if "assessment_answers" not in st.session_state:
        st.session_state.assessment_answers = {}
    if "completed_activities" not in st.session_state:
        st.session_state.completed_activities = set()
    if "feedback" not in st.session_state:
        st.session_state.feedback = ""
    if "prediction" not in st.session_state:
        st.session_state.prediction = None
    if "weekly_plan" not in st.session_state:
        st.session_state.weekly_plan = None
    if "model_input" not in st.session_state:
        st.session_state.model_input = None

    # Apply programmatic navigation BEFORE the radio widget is instantiated.
    # Streamlit does not allow changing a widget key after that widget is created.
    if "requested_page" in st.session_state:
        st.session_state["nav_page"] = st.session_state.pop("requested_page")

    # ---------- Sidebar ----------
    with st.sidebar:
        st.markdown('<div class="brand">🧠 StressSense</div>', unsafe_allow_html=True)
        st.caption("Your stress & wellbeing companion")
        st.divider()

        page_options = [
            "Dashboard",
            "Stress Assessment",
            "My Results",
            "Weekly Plan",
            "Progress & Feedback",
            "Assessment History",
            "My Profile",
        ]
        if "nav_page" not in st.session_state:
            st.session_state.nav_page = "Dashboard"
        page = st.radio(
            "WORKSPACE",
            page_options,
            key="nav_page",
            label_visibility="visible",
        )
        st.divider()
        st.markdown("**Your profile**")
        sidebar_name = st.text_input(
            "Display name",
            value=st.session_state.profile_name,
            placeholder="Enter your name",
            label_visibility="collapsed",
            key="sidebar_display_name",
        )
        st.session_state.profile_name = sidebar_name
        role = st.selectbox(
            "User type",
            ["Student", "Employee", "Faculty Member", "Other Adult"],
            index=["Student", "Employee", "Faculty Member", "Other Adult"].index(
                st.session_state.user_type
            ),
            key="sidebar_user_type",
        )
        st.session_state.user_type = role
        if st.button("Log out", use_container_width=True):
            for state_key in list(st.session_state.keys()):
                del st.session_state[state_key]
            st.rerun()
    

    display_name = st.session_state.profile_name.strip() or "there"

    # ---------- Shared header ----------
    st.markdown(
        f"""
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:1rem;">
          <div>
            <div style="color:#64748B;font-size:.85rem;">STRESSSENSE WORKSPACE</div>
            <div style="color:#183153;font-size:1.45rem;font-weight:750;">{page}</div>
          </div>
          <div style="background:white;border:1px solid #E5EAF3;border-radius:999px;padding:.55rem .9rem;color:#385477;">
            {role}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------- Load the current model artifact ----------
    MODEL_PATH = Path("models/stresssense_model.pkl")
    model_artifact = None
    model_load_error = None
    if MODEL_PATH.exists():
        try:
            model_artifact = joblib.load(MODEL_PATH)
        except Exception as exc:
            model_load_error = str(exc)
    else:
        model_load_error = f"Model file not found: {MODEL_PATH}. Train the model first."


    def role_to_model(role_name):
        return "Faculty" if role_name == "Faculty Member" else role_name


    def make_model_row(answers):
        # Map assessment answers to the exact columns used to train StressSense.
        return pd.DataFrame([{
            "user_type": role_to_model(answers["role"]),
            "age": answers["age"],
            "gender": answers["gender"],
            "sleep_hours": answers["sleep_hours"],
            "exercise_sessions_per_week": answers["exercise_sessions_per_week"],
            "screen_time_hours": answers["screen_time_hours"],
            "social_media_hours": answers["social_media_hours"],
            "anxiety_rating": answers["anxiety_rating"],
            "social_support": answers["social_support"],
            "peer_pressure": answers["peer_pressure"],
            "financial_stress": answers["financial_stress"],
            "health_concern": answers["health_concern"],
            "study_work_hours": answers["study_work_hours"],
            "deadlines_or_exams_next_week": answers["deadlines_or_exams_next_week"],
            "responsibility_load": answers["responsibility_load"],
        }])

    # Rebuild the model input from the logged-in user's saved latest assessment.
    if st.session_state.get("prediction") and st.session_state.get("assessment_answers") and st.session_state.get("model_input") is None:
        st.session_state.model_input = make_model_row(st.session_state.assessment_answers)

    def get_pipeline(artifact):
        # train_model.py saves a dictionary containing the fitted pipeline under "model".
        return artifact.get("model") if isinstance(artifact, dict) else artifact


    def get_explanation(pipeline, input_row, predicted_label):
        # Return model coefficient associations when available.
        try:
            preprocessor = pipeline.named_steps["preprocessor"]
            classifier = pipeline.named_steps.get("classifier")
            if classifier is None:
                classifier = pipeline.steps[-1][1]
            names = preprocessor.get_feature_names_out()
            classes = list(classifier.classes_)
            class_index = classes.index(predicted_label)
            coefficients = classifier.coef_[class_index]
            table = pd.DataFrame({"feature": names, "coefficient": coefficients})
            table["feature"] = table["feature"].str.replace("numeric__", "", regex=False).str.replace("categorical__", "", regex=False).str.replace("_", " ")
            positive = table.sort_values("coefficient", ascending=False).head(5)
            negative = table.sort_values("coefficient", ascending=True).head(5)
            return positive, negative, None
        except Exception as exc:
            return None, None, str(exc)


    # ---------- Dashboard ----------
    if page == "Dashboard":
        st.markdown(
            f'''<div class="hero"><h1>Welcome, {display_name} 👋</h1><p>Understand your everyday stress and explore practical wellbeing steps tailored to your routine.</p></div>''',
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Latest assessment", "Completed" if st.session_state.prediction else "Not completed")
        c2.metric("Weekly activities", f"{len(st.session_state.completed_activities)} / 7")
        c3.metric("Current plan", "Generated" if st.session_state.weekly_plan else "Not generated")
        left, right = st.columns([1.4, 1])
        with left:
            st.subheader("Your next step")
            st.markdown('<div class="section-note">Complete an assessment to receive a model prediction, review contributing model factors, and view a personalized seven-day wellbeing plan.</div>', unsafe_allow_html=True)
            if st.button("Start stress assessment", type="primary", use_container_width=True):
                st.session_state["requested_page"] = "Stress Assessment"
                st.rerun()
        with right:
            st.subheader("Your StressSense journey")
            st.write("1. Complete your assessment")
            st.write("2. Review your predicted category and model factors")
            st.write("3. Follow your seven-day wellbeing plan")
            st.write("4. Track activities and share feedback")
        st.caption("Prototype note: the model was trained on synthetic data. Results demonstrate the software workflow and are not validated real-world or clinical assessments.")

    # ---------- Assessment ----------
    elif page == "Stress Assessment":
        st.subheader("Tell us about your everyday routine")
        st.caption("Answer based on your recent routine. Your assessment is saved to your account in the local StressSense database.")
        with st.form("stress_assessment_form"):
            st.markdown("#### 1 · About you and your daily routine")
            a, b = st.columns(2)
            with a:
                age = st.number_input("Age", min_value=18, max_value=100, value=25, step=1)
                gender = st.selectbox("Gender", ["Female", "Male", "Other", "Prefer not to say"])
                sleep = st.slider("Average sleep per night (hours)", 0.0, 12.0, 7.0, 0.5)
                exercise = st.slider("Exercise sessions per week", 0, 14, 3, 1)
                screen_time = st.slider("Daily screen time (hours)", 0.0, 18.0, 6.0, 0.5)
            with b:
                social_media = st.slider("Social media use per day (hours)", 0.0, 12.0, 2.0, 0.5)
                social_support = st.slider("Social support (1 = low, 5 = high)", 1, 5, 3)
                anxiety = st.slider("Self-reported anxiety / feeling overwhelmed (1–10)", 1, 10, 5)
                peer_pressure = st.slider("Peer or social pressure (1–5)", 1, 5, 3)

            st.markdown(f"#### 2 · {role}-specific responsibilities")
            if role == "Student":
                daily_hours = st.slider("Study hours per day", 0, 18, 4)
                responsibility = st.slider("Academic responsibility load (1–5)", 1, 5, 3)
                deadlines = st.selectbox("Exams or deadlines in the next week?", ["No", "Yes"])
            elif role == "Employee":
                daily_hours = st.slider("Work hours per day", 0, 18, 8)
                responsibility = st.slider("Work responsibility load (1–5)", 1, 5, 3)
                deadlines = st.selectbox("Major deadlines in the next week?", ["No", "Yes"])
            elif role == "Faculty Member":
                daily_hours = st.slider("Teaching / work hours per day", 0, 18, 7)
                responsibility = st.slider("Teaching and administrative responsibility load (1–5)", 1, 5, 3)
                deadlines = st.selectbox("Exams, grading, or deadlines in the next week?", ["No", "Yes"])
            else:
                daily_hours = st.slider("Daily work or responsibility hours", 0, 18, 6)
                responsibility = st.slider("Daily responsibility load (1–5)", 1, 5, 3)
                deadlines = st.selectbox("Important commitments in the next week?", ["No", "Yes"])

            st.markdown("#### 3 · Other factors")
            c, d = st.columns(2)
            with c:
                financial_stress = st.slider("Financial stress (1 = low, 5 = high)", 1, 5, 2)
            with d:
                health_concern = st.slider("Concern about health (1 = low, 5 = high)", 1, 5, 2)
            submitted = st.form_submit_button("Predict my stress level", type="primary", use_container_width=True)

        if submitted:
            answers = {
                "role": role, "age": int(age), "gender": gender,
                "sleep_hours": float(sleep), "exercise_sessions_per_week": int(exercise),
                "screen_time_hours": float(screen_time), "social_media_hours": float(social_media),
                "social_support": int(social_support), "anxiety_rating": int(anxiety),
                "peer_pressure": int(peer_pressure), "financial_stress": int(financial_stress),
                "health_concern": int(health_concern), "study_work_hours": int(daily_hours),
                "deadlines_or_exams_next_week": 1 if deadlines == "Yes" else 0,
                "responsibility_load": int(responsibility), "saved_on": str(date.today()),
            }
            if model_artifact is None:
                st.error("The trained StressSense model could not be loaded. " + str(model_load_error))
            else:
                try:
                    pipeline = get_pipeline(model_artifact)
                    row = make_model_row(answers)
                    prediction = str(pipeline.predict(row)[0]).title()
                    # Normalize legacy Medium label if the loaded artifact uses that spelling.
                    if prediction == "Medium":
                        prediction = "Moderate"
                    probabilities = None
                    if hasattr(pipeline, "predict_proba"):
                        raw_prob = pipeline.predict_proba(row)[0]
                        classes = list(pipeline.classes_)
                        probabilities = {str(label).title(): float(prob) for label, prob in zip(classes, raw_prob)}
                    st.session_state.assessment_answers = answers
                    st.session_state.assessment_submitted = True
                    st.session_state.model_input = row
                    st.session_state.prediction = prediction
                    st.session_state.prediction_probabilities = probabilities
                    if generate_seven_day_plan is not None:
                        st.session_state.weekly_plan = generate_seven_day_plan(
                            stress_level=prediction,
                            sleep_hours=answers["sleep_hours"],
                            screen_time_hours=answers["screen_time_hours"],
                            exercise_sessions_per_week=answers["exercise_sessions_per_week"],
                            responsibility_load=answers["responsibility_load"],
                            social_support=answers["social_support"],
                            anxiety_rating=answers["anxiety_rating"],
                        )
                    st.session_state.current_assessment_id = save_assessment(st.session_state.user_id, answers, prediction, probabilities, st.session_state.weekly_plan)
                    st.success("Assessment complete. Your result and weekly plan are saved to your account.")
                    st.info("Open **My Results** to review your prediction and model explanation, or **Weekly Plan** to view your recommendations.")
                except Exception as exc:
                    st.error("Prediction could not be completed. Check that the saved model matches the dataset features in this app.")
                    st.exception(exc)

    # ---------- Results ----------
    elif page == "My Results":
        st.subheader("Your assessment results")
        if not st.session_state.prediction or st.session_state.model_input is None:
            st.info("Complete the Stress Assessment first to see your prediction and explanation.")
        else:
            prediction = st.session_state.prediction
            if prediction == "High":
                st.error("Predicted stress level: HIGH")
            elif prediction in ("Moderate", "Medium"):
                st.warning("Predicted stress level: MODERATE")
            else:
                st.success("Predicted stress level: LOW")
            st.caption(f"User type: {st.session_state.assessment_answers.get('role', role)} · Assessment date: {st.session_state.assessment_answers.get('saved_on', '—')}")
            st.write("This category is the output of the trained model for the responses you entered. It is not a clinical diagnosis.")
            probs = st.session_state.get("prediction_probabilities")
            if probs:
                st.markdown("#### Model class probabilities")
                for label, probability in probs.items():
                    st.progress(probability, text=f"{label}: {probability:.0%}")
            st.markdown("#### Factors influencing this model prediction")
            pipeline = get_pipeline(model_artifact) if model_artifact is not None else None
            if pipeline is not None:
                positive, negative, explanation_error = get_explanation(pipeline, st.session_state.model_input, prediction if prediction != "Moderate" else "Moderate")
                if positive is not None:
                    x, y = st.columns(2)
                    with x:
                        st.markdown("**Features with positive coefficients**")
                        st.dataframe(positive.rename(columns={"feature": "Feature", "coefficient": "Coefficient"}).assign(Coefficient=lambda df: df["Coefficient"].round(3)), hide_index=True, use_container_width=True)
                    with y:
                        st.markdown("**Features with negative coefficients**")
                        st.dataframe(negative.rename(columns={"feature": "Feature", "coefficient": "Coefficient"}).assign(Coefficient=lambda df: df["Coefficient"].round(3)), hide_index=True, use_container_width=True)
                    st.caption("These are logistic-regression coefficient associations, not causal effects. Categorical features are represented by encoded columns.")
                else:
                    st.warning("Coefficient explanation is unavailable for this model artifact.")
                    if explanation_error:
                        st.caption(explanation_error)
            else:
                st.warning("The model artifact is not available for explanations.")
            st.markdown("#### Model validation note")
            st.warning("StressSense currently uses a synthetic dataset. Accuracy and explanations from this prototype do not establish real-world or clinical validity.")
            st.markdown("#### Download your report")
            try:
                pdf_positive, pdf_negative = None, None
                if pipeline is not None:
                    pdf_positive, pdf_negative, _ = get_explanation(pipeline, st.session_state.model_input, prediction)
                pdf_bytes = build_pdf_report(
                    st.session_state.profile_name, role, st.session_state.assessment_answers,
                    prediction, st.session_state.get("prediction_probabilities"),
                    st.session_state.weekly_plan, st.session_state.completed_activities,
                    pdf_positive, pdf_negative
                )
                st.download_button(
                    "📄 Download my StressSense report (PDF)", data=pdf_bytes,
                    file_name=f"StressSense_Report_{date.today().isoformat()}.pdf",
                    mime="application/pdf", use_container_width=True
                )
            except Exception as pdf_error:
                st.error(str(pdf_error))

    # ---------- Weekly plan ----------
    elif page == "Weekly Plan":
        st.subheader("Your seven-day wellbeing plan")
        plan_data = st.session_state.weekly_plan
        if not plan_data:
            st.info("Complete a Stress Assessment first to generate a plan based on your predicted stress level and responses.")
        else:
            st.write(f"**Predicted category:** {plan_data['stress_level']}")
            st.write(plan_data["overall_focus"])
            st.markdown("#### Personalized suggestions")
            if plan_data["personalized_tips"]:
                for tip in plan_data["personalized_tips"]:
                    st.markdown(f"- {tip}")
            else:
                st.write("Your current responses did not trigger any additional tailored tips. Use the daily plan below as a starting point.")
            st.markdown("#### Day-by-day plan")
            activities = [item["focus"] for item in plan_data["seven_day_plan"]]
            for i, activity in enumerate(activities):
                checked = st.checkbox(
                    f"Day {i + 1} · {activity}",
                    value=activity in st.session_state.completed_activities,
                    key=f"activity_{i}",
                )
                if checked:
                    st.session_state.completed_activities.add(activity)
                else:
                    st.session_state.completed_activities.discard(activity)
            progress = len(st.session_state.completed_activities) / 7
            st.progress(progress, text=f"{len(st.session_state.completed_activities)} of 7 activities completed")
            update_latest_assessment(st.session_state.user_id, completed=st.session_state.completed_activities)
            st.caption(plan_data["disclaimer"])
            st.caption("Your activity completion is saved to your account.")

    # ---------- Progress and feedback ----------
    elif page == "Progress & Feedback":
        st.subheader("Progress & feedback")
        completed = len(st.session_state.completed_activities)
        a, b = st.columns(2)
        a.metric("Activities completed", f"{completed} / 7")
        b.metric("Completion rate", f"{completed / 7:.0%}")
        st.markdown("#### How helpful did the activities feel?")
        feedback_rating = st.slider("Rate this week's activities", 1, 5, 3)
        feedback_text = st.text_area("What worked, or what would you change?", value=st.session_state.feedback)
        if st.button("Save feedback", type="primary"):
            st.session_state.feedback = feedback_text
            st.session_state["feedback_rating"] = feedback_rating
            update_latest_assessment(st.session_state.user_id, feedback_rating=feedback_rating, feedback_text=feedback_text)
            st.success("Feedback saved to your account.")
        st.caption("Your feedback is saved to your account when you submit it.")

    # ---------- Assessment history ----------
    elif page == "Assessment History":
        st.subheader("Your assessment history")
        history_rows = load_assessment_history(st.session_state.user_id)
        if not history_rows:
            st.info("No saved assessments yet. Complete a Stress Assessment to begin your history.")
        else:
            history_df = pd.DataFrame(history_rows)
            history_df = history_df.rename(columns={
                "assessment_id": "Assessment ID",
                "assessment_date": "Date",
                "stress_level": "Predicted stress level"
            })
            st.dataframe(history_df, hide_index=True, use_container_width=True)
            st.caption("Your history is retrieved only for the currently signed-in account.")

    # ---------- Profile ----------
    elif page == "My Profile":
        st.subheader("Your profile")
        name = st.text_input("Name", value=st.session_state.profile_name)
        user_type = st.selectbox(
            "User type",
            ["Student", "Employee", "Faculty Member", "Other Adult"],
            index=["Student", "Employee", "Faculty Member", "Other Adult"].index(role),
        )
        if st.button("Update profile", type="primary"):
            st.session_state.profile_name = name
            st.session_state.user_type = user_type
            update_user_profile(st.session_state.user_id, name, user_type)
            st.success("Profile updated in your account.")
            st.rerun()
        st.markdown("#### Privacy and scope")
        st.write("StressSense is intended for wellbeing support, not clinical diagnosis.")
        st.write("Your profile and assessment history are stored in a local SQLite database and retrieved using your account ID. This is a local prototype, not a production-hosted security system.")


else:
    st.markdown("<div style='max-width:760px;margin:3rem auto 1rem auto;text-align:center;'><div style='font-size:3rem;'>🧠</div><h1 style='color:#183153;'>Welcome to StressSense</h1><p style='color:#64748B;'>Sign in to access your private wellbeing workspace.</p></div>", unsafe_allow_html=True)
    login_tab, register_tab = st.tabs(["Log in", "Create account"])
    with login_tab:
        with st.form("login_form"):
            login_email = st.text_input("Email address", key="login_email")
            login_password = st.text_input("Password", type="password", key="login_password")
            login_submit = st.form_submit_button("Log in", type="primary", use_container_width=True)
        if login_submit:
            account = authenticate_user(login_email, login_password)
            if account:
                st.session_state.authenticated = True
                st.session_state.user_id = int(account["id"])
                st.session_state.profile_name = account["display_name"]
                st.session_state.user_type = account["user_type"]
                latest = load_latest_assessment(account["id"])
                if latest:
                    st.session_state.current_assessment_id = latest["assessment_id"]
                    st.session_state.assessment_answers = json.loads(latest["answers_json"])
                    st.session_state.prediction = latest["prediction"]
                    st.session_state.prediction_probabilities = json.loads(latest["probabilities_json"]) if latest["probabilities_json"] else None
                    st.session_state.completed_activities = set(json.loads(latest["completed_json"]) if latest["completed_json"] else [])
                    st.session_state.feedback = latest.get("feedback_text") or ""
                    if latest.get("feedback_rating") is not None:
                        st.session_state.feedback_rating = latest["feedback_rating"]
                    saved_role = st.session_state.assessment_answers.get("role", account["user_type"])
                    if generate_seven_day_plan is not None:
                        st.session_state.weekly_plan = generate_seven_day_plan(
                            stress_level=latest["prediction"],
                            sleep_hours=st.session_state.assessment_answers["sleep_hours"],
                            screen_time_hours=st.session_state.assessment_answers["screen_time_hours"],
                            exercise_sessions_per_week=st.session_state.assessment_answers["exercise_sessions_per_week"],
                            responsibility_load=st.session_state.assessment_answers["responsibility_load"],
                            social_support=st.session_state.assessment_answers["social_support"],
                            anxiety_rating=st.session_state.assessment_answers["anxiety_rating"]
                        )
                        persisted_items = latest.get("recommendations", [])
                        if persisted_items:
                            st.session_state.weekly_plan["seven_day_plan"] = [
                                {"day": r["day_number"], "focus": r["recommendation_text"]}
                                for r in persisted_items
                            ]
                    st.session_state.assessment_answers["saved_on"] = latest["assessment_date"][:10]
                    st.session_state.assessment_submitted = True
                    st.session_state.model_input = None
                st.session_state.nav_page = "Dashboard"
                st.rerun()
            else:
                st.error("Email or password is incorrect.")
    with register_tab:
        with st.form("register_form"):
            reg_name = st.text_input("Full name", key="reg_name")
            reg_email = st.text_input("Email address", key="reg_email")
            reg_type = st.selectbox("User type", ["Student", "Employee", "Faculty Member", "Other Adult"], key="reg_type")
            reg_password = st.text_input("Create password", type="password", key="reg_password")
            reg_confirm = st.text_input("Confirm password", type="password", key="reg_confirm")
            reg_submit = st.form_submit_button("Create my account", type="primary", use_container_width=True)
        if reg_submit:
            if not reg_name.strip() or not reg_email.strip() or "@" not in reg_email:
                st.error("Enter your name and a valid email address.")
            elif len(reg_password) < 8:
                st.error("Use a password with at least 8 characters.")
            elif reg_password != reg_confirm:
                st.error("The passwords do not match.")
            else:
                new_user_id, error = create_account(reg_email, reg_password, reg_name, reg_type)
                if error:
                    st.error(error)
                else:
                    st.session_state.authenticated = True
                    st.session_state.user_id = int(new_user_id)
                    st.session_state.profile_name = reg_name.strip()
                    st.session_state.user_type = reg_type
                    st.session_state.nav_page = "Dashboard"
                    st.success("Your account has been created.")
                    st.rerun()
    st.caption("Your account data is stored in a local SQLite database on the computer running StressSense. Use a unique password and do not use this local prototype to store highly sensitive information.")
