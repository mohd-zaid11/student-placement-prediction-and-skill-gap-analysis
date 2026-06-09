"""Streamlit app for student placement prediction and skill gap analysis."""

from __future__ import annotations

import sys
import io
from pathlib import Path
from datetime import datetime
import streamlit as st

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

# Allow imports from the src package when running from the project root
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
  sys.path.insert(0, str(SRC_DIR))

from predict import predict_placement
from skill_gap import PLACEMENT_READY_MESSAGE, analyze_skill_gap

# Skill values for the ML model (trained on a 1-10 scale)
SKILL_PRESENT = 8
SKILL_ABSENT = 1


def build_student_dict(
  cgpa: float,
  aptitude_score: float,
  communication_score: float,
  projects: int,
  internship: bool,
  python_skill: bool,
  sql_skill: bool,
  powerbi_skill: bool,
) -> dict:
  """Build a student profile dictionary from form inputs."""
  return {
    "CGPA": cgpa,
    "AptitudeScore": aptitude_score,
    "CommunicationScore": communication_score,
    "Internship": 1 if internship else 0,
    "Projects": projects,
    "PythonSkill": 1 if python_skill else 0,
    "SQLSkill": 1 if sql_skill else 0,
    "PowerBISkill": 1 if powerbi_skill else 0,
  }


def build_model_input(student: dict) -> list:
  """
  Convert student data to the feature list expected by predict_placement.

  Skill checkboxes are mapped to model-friendly values on a 1-10 scale.
  """
  return [
    student["CGPA"],
    student["AptitudeScore"],
    student["CommunicationScore"],
    student["Internship"],
    student["Projects"],
    SKILL_PRESENT if student["PythonSkill"] else SKILL_ABSENT,
    SKILL_PRESENT if student["SQLSkill"] else SKILL_ABSENT,
    SKILL_PRESENT if student["PowerBISkill"] else SKILL_ABSENT,
  ]


def get_strengths(student: dict) -> list[str]:
  """Return profile strengths based on student attributes."""
  strengths: list[str] = []

  if float(student["CGPA"]) >= 8:
    strengths.append("Strong CGPA (8.0 or above)")

  if int(student["Internship"]) == 1:
    strengths.append("Internship experience")

  if int(student["PythonSkill"]) == 1:
    strengths.append("Python skill")

  if int(student["SQLSkill"]) == 1:
    strengths.append("SQL skill")

  if int(student["PowerBISkill"]) == 1:
    strengths.append("Power BI skill")

  if float(student["CommunicationScore"]) >= 75:
    strengths.append("Strong communication score (75+)")

  if float(student["AptitudeScore"]) >= 75:
    strengths.append("Strong aptitude score (75+)")

  return strengths


def get_readiness_label(score: float) -> str:
  """Map placement probability to a readiness label."""
  if score >= 70:
    return "High"
  if score >= 40:
    return "Moderate"
  return "Low"


def render_sidebar_inputs() -> tuple[dict | None, bool]:
  """Render sidebar inputs and return student data when prediction is requested."""
  with st.sidebar:
    st.header("📋 Student Profile")
    st.markdown("Enter student details, then run the placement prediction.")

    cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
    aptitude_score = st.slider("Aptitude Score", min_value=0, max_value=100, value=65)
    communication_score = st.slider(
      "Communication Score",
      min_value=0,
      max_value=100,
      value=65,
    )
    projects = st.number_input("Projects", min_value=0, max_value=20, value=2, step=1)

    st.markdown("---")
    st.subheader("Experience & Skills")

    internship = st.checkbox("Internship")
    python_skill = st.checkbox("Python Skill")
    sql_skill = st.checkbox("SQL Skill")
    powerbi_skill = st.checkbox("Power BI Skill")

    predict_clicked = st.button("Predict Placement", type="primary", use_container_width=True)

  if not predict_clicked:
    return None, False

  student = build_student_dict(
    cgpa=cgpa,
    aptitude_score=float(aptitude_score),
    communication_score=float(communication_score),
    projects=int(projects),
    internship=internship,
    python_skill=python_skill,
    sql_skill=sql_skill,
    powerbi_skill=powerbi_skill,
  )
  return student, True


def render_metric_cards(prediction: str, probability: float) -> None:
  """Display key placement metrics at the top of the dashboard."""
  readiness_score = probability
  readiness_label = get_readiness_label(readiness_score)

  metric_col1, metric_col2, metric_col3 = st.columns(3)

  with metric_col1:
    st.metric(
      label="📊 Placement Probability",
      value=f"{probability:.1f}%",
    )

  with metric_col2:
    st.metric(
      label="🎯 Placement Status",
      value=prediction,
    )

  with metric_col3:
    st.metric(
      label="✅ Readiness Score",
      value=f"{readiness_score:.1f}%",
      delta=readiness_label,
      delta_color="normal",
    )


def render_strengths_section(student: dict) -> None:
  """Display student strengths in a two-column layout."""
  st.subheader("💪 Strengths")
  strengths = get_strengths(student)

  if not strengths:
    st.info("No standout strengths identified yet. Focus on the improvement areas below.")
    return

  left_col, right_col = st.columns(2)
  midpoint = (len(strengths) + 1) // 2

  with left_col:
    for strength in strengths[:midpoint]:
      st.success(f"✓ {strength}")

  with right_col:
    for strength in strengths[midpoint:]:
      st.success(f"✓ {strength}")


def render_improvement_section(recommendations: list[str]) -> None:
  """Display skill gap recommendations as areas for improvement."""
  st.subheader("📈 Areas for Improvement")

  if len(recommendations) == 1 and recommendations[0] == PLACEMENT_READY_MESSAGE:
    st.success(f"✓ {recommendations[0]}")
    return

  left_col, right_col = st.columns(2)
  midpoint = (len(recommendations) + 1) // 2

  with left_col:
    for recommendation in recommendations[:midpoint]:
      st.warning(f"• {recommendation}")

  with right_col:
    for recommendation in recommendations[midpoint:]:
      st.warning(f"• {recommendation}")


def get_final_recommendation(probability: float) -> tuple[str, str]:
  """Return a categorical recommendation based on placement probability."""
  if probability >= 70:
    return "Placement Ready", "#27ae60"  # Green
  if probability >= 40:
    return "Nearly Placement Ready", "#e67e22"  # Orange
  return "Requires Significant Improvement", "#c0392b"  # Red


def get_top_drivers() -> list[str]:
  """Identify the top 3 most influential features from the model."""
  from predict import MODEL_PATH

  try:
    model = joblib.load(MODEL_PATH)
    if hasattr(model, "feature_importances_"):
      features = [
        "CGPA",
        "Aptitude",
        "Communication",
        "Internship",
        "Projects",
        "Python",
        "SQL",
        "Power BI",
      ]
      importances = model.feature_importances_
      sorted_idx = importances.argsort()[::-1]
      return [features[i] for i in sorted_idx[:3]]
  except Exception:
    pass
  return ["CGPA", "Aptitude Score", "Projects"]


def generate_report_pdf() -> io.BytesIO:
  """Generate a professional PDF report from session state data."""
  student = st.session_state.get("student", {})
  prediction = st.session_state.get("prediction", "N/A")
  probability = st.session_state.get("probability", 0.0)
  recommendations = st.session_state.get("recommendations", [])
  strengths = get_strengths(student)

  buffer = io.BytesIO()
  doc = SimpleDocTemplate(
    buffer,
    pagesize=letter,
    rightMargin=72,
    leftMargin=72,
    topMargin=72,
    bottomMargin=18,
  )

  styles = getSampleStyleSheet()
  title_style = ParagraphStyle(
    "TitleStyle",
    parent=styles["Heading1"],
    alignment=TA_CENTER,
    fontSize=22,
    spaceAfter=20,
    textColor=colors.HexColor("#2c3e50"),
  )
  section_style = ParagraphStyle(
    "SectionStyle",
    parent=styles["Heading2"],
    fontSize=14,
    spaceBefore=12,
    spaceAfter=6,
    textColor=colors.HexColor("#2980b9"),
    borderPadding=2,
  )
  normal_style = styles["Normal"]

  story = []

  # Header
  story.append(Paragraph("STUDENT PLACEMENT ANALYSIS REPORT", title_style))
  story.append(
    Paragraph(f"Generation Date: {datetime.now().strftime('%B %d, %Y')}", styles["Normal"])
  )
  story.append(Spacer(1, 0.2 * inch))

  # Summary Table
  rec_text, rec_color = get_final_recommendation(probability)
  status_color = colors.HexColor("#27ae60") if prediction == "Placed" else colors.HexColor("#c0392b")

  summary_data = [
    [
      Paragraph("<b>Placement Status</b>", normal_style),
      Paragraph("<b>Probability Score</b>", normal_style),
      Paragraph("<b>Readiness Level</b>", normal_style),
    ],
    [
      Paragraph(f"<font color='{status_color}'><b>{prediction}</b></font>", normal_style),
      Paragraph(f"<b>{probability:.1f}%</b>", normal_style),
      Paragraph(f"<font color='{rec_color}'><b>{rec_text}</b></font>", normal_style),
    ],
  ]

  summary_table = Table(summary_data, colWidths=[2 * inch, 2 * inch, 2 * inch])
  summary_table.setStyle(
    TableStyle(
      [
        ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 12),
      ]
    )
  )
  story.append(summary_table)
  story.append(Spacer(1, 0.3 * inch))

  # Candidate Profile
  story.append(Paragraph("Candidate Profile", section_style))
  profile_data = [
    ["Metric", "Value", "Metric", "Value"],
    ["CGPA", str(student.get("CGPA")), "Projects", str(student.get("Projects"))],
    ["Aptitude", f"{student.get('AptitudeScore')}%", "Internship", "Yes" if student.get("Internship") else "No"],
    ["Communication", f"{student.get('CommunicationScore')}%", "Python", "Yes" if student.get("PythonSkill") else "No"],
    ["SQL", "Yes" if student.get("SQLSkill") else "No", "Power BI", "Yes" if student.get("PowerBISkill") else "No"],
  ]
  profile_table = Table(profile_data, colWidths=[1.5 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch])
  profile_table.setStyle(
    TableStyle(
      [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f8f9fa")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
      ]
    )
  )
  story.append(profile_table)

  # Top Placement Drivers
  story.append(Spacer(1, 0.2 * inch))
  story.append(Paragraph("Top Placement Drivers", section_style))
  drivers = get_top_drivers()
  story.append(Paragraph(f"The top factors influencing this outcome: <b>{', '.join(drivers)}</b>", normal_style))

  # Analysis
  col1_data = []
  col1_data.append([Paragraph("Strength Analysis", section_style)])
  if strengths:
    for s in strengths:
      col1_data.append([Paragraph(f"<font color='#27ae60'>●</font> {s}", normal_style)])
  else:
    col1_data.append([Paragraph("No specific strengths identified.", normal_style)])

  col2_data = []
  col2_data.append([Paragraph("Skill Gap Analysis", section_style)])
  if recommendations and recommendations[0] != PLACEMENT_READY_MESSAGE:
    for r in recommendations:
      col2_data.append([Paragraph(f"<font color='#c0392b'>●</font> {r}", normal_style)])
  else:
    col2_data.append([Paragraph("<font color='#27ae60'>● Profile is placement ready.</font>", normal_style)])

  # Layout Strengths and Gaps in columns using a table
  analysis_table = Table(
    [[Table(col1_data), Table(col2_data)]],
    colWidths=[3 * inch, 3 * inch],
  )
  analysis_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
  story.append(Spacer(1, 0.2 * inch))
  story.append(analysis_table)

  # Footer
  story.append(Spacer(1, 1 * inch))
  story.append(
    Paragraph(
      "<hr/>Generated by Student Placement Prediction & Skill Gap Analysis System",
      ParagraphStyle("Footer", parent=normal_style, alignment=TA_CENTER, fontSize=8, textColor=colors.grey),
    )
  )

  doc.build(story)
  buffer.seek(0)
  return buffer


def render_download_section() -> None:
  """Render the report download section with a button."""
  st.markdown("---")
  st.header("📄 Download Report")
  st.markdown("Export a professional PDF analysis of this placement result.")

  try:
    pdf_buffer = generate_report_pdf()

    st.download_button(
      label="📄 Download PDF Report",
      data=pdf_buffer,
      file_name=f"placement_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
      mime="application/pdf",
      use_container_width=True,
    )
  except Exception as e:
    st.error(f"Failed to generate PDF report: {e}")
    st.exception(e)


def run_prediction(student: dict) -> None:
  """Execute placement prediction and skill gap analysis."""
  model_input = build_model_input(student)

  try:
    prediction_result = predict_placement(model_input)
  except (FileNotFoundError, ValueError, TypeError, RuntimeError) as error:
    st.error(f"Prediction failed: {error}")
    return

  try:
    recommendations = analyze_skill_gap(student)
  except (ValueError, TypeError) as error:
    st.error(f"Skill gap analysis failed: {error}")
    return

  st.session_state["student"] = student
  st.session_state["prediction"] = prediction_result["prediction"]
  st.session_state["probability"] = float(prediction_result["probability"])
  st.session_state["recommendations"] = recommendations


def render_results() -> None:
  """Render dashboard sections from stored session results."""
  prediction = st.session_state["prediction"]
  probability = st.session_state["probability"]
  student = st.session_state["student"]
  recommendations = st.session_state["recommendations"]

  if prediction == "Placed":
    st.success("This student profile shows a strong likelihood of placement.")
  else:
    st.warning("This student profile may need improvement before placement.")

  render_metric_cards(prediction, probability)

  st.markdown("---")
  render_strengths_section(student)

  st.markdown("---")
  render_improvement_section(recommendations)


def main() -> None:
  st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓",
    layout="wide",
  )

  st.title("🎓 Student Placement Prediction & Skill Gap Analysis")
  st.markdown(
    "Use the sidebar to enter student details, predict placement outcomes, "
    "and review strengths alongside personalized improvement recommendations."
  )

  student, predict_clicked = render_sidebar_inputs()

  if predict_clicked and student is not None:
    run_prediction(student)

  if st.session_state.get("prediction"):
    st.markdown("---")
    st.header("📌 Placement Dashboard")
    render_results()
    render_download_section()
  else:
    st.info("👈 Enter student details in the sidebar and click **Predict Placement** to begin.")


if __name__ == "__main__":
  main()
