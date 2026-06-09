"""Skill gap analysis for student placement readiness."""

from __future__ import annotations

REQUIRED_FIELDS = [
  "CGPA",
  "AptitudeScore",
  "CommunicationScore",
  "Internship",
  "Projects",
  "PythonSkill",
  "SQLSkill",
  "PowerBISkill",
]

PLACEMENT_READY_MESSAGE = "Profile looks placement-ready."


def analyze_skill_gap(student_data: dict) -> list[str]:
  """
  Analyze a student profile and return placement readiness recommendations.

  Args:
    student_data: Dictionary containing student attributes:
      - CGPA
      - AptitudeScore
      - CommunicationScore
      - Internship (0 or 1)
      - Projects
      - PythonSkill (0 or 1)
      - SQLSkill (0 or 1)
      - PowerBISkill (0 or 1)

  Returns:
    List of recommendation strings. Returns a single readiness message when
    no gaps are found.

  Raises:
    TypeError: If student_data is not a dictionary.
    ValueError: If required fields are missing or invalid.
  """
  if not isinstance(student_data, dict):
    raise TypeError("student_data must be a dictionary.")

  missing_fields = [field for field in REQUIRED_FIELDS if field not in student_data]
  if missing_fields:
    raise ValueError(f"Missing required fields: {', '.join(missing_fields)}")

  recommendations: list[str] = []

  # Technical skill gaps
  if int(student_data["PythonSkill"]) == 0:
    recommendations.append("Recommend learning Python.")

  if int(student_data["SQLSkill"]) == 0:
    recommendations.append("Recommend learning SQL.")

  if int(student_data["PowerBISkill"]) == 0:
    recommendations.append("Recommend learning Power BI.")

  # Experience gaps
  if int(student_data["Internship"]) == 0:
    recommendations.append("Recommend gaining internship experience.")

  if int(student_data["Projects"]) < 3:
    recommendations.append("Recommend building more projects.")

  # Soft skill and aptitude gaps
  if float(student_data["CommunicationScore"]) < 70:
    recommendations.append("Recommend improving communication skills.")

  if float(student_data["AptitudeScore"]) < 70:
    recommendations.append("Recommend aptitude preparation.")

  if not recommendations:
    return [PLACEMENT_READY_MESSAGE]

  return recommendations


if __name__ == "__main__":
  # Sample student with multiple skill and experience gaps
  sample_student = {
    "CGPA": 7.8,
    "AptitudeScore": 62.0,
    "CommunicationScore": 65.0,
    "Internship": 0,
    "Projects": 1,
    "PythonSkill": 0,
    "SQLSkill": 1,
    "PowerBISkill": 0,
  }

  print("Sample student skill gap analysis:")
  for recommendation in analyze_skill_gap(sample_student):
    print(f"- {recommendation}")
