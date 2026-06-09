"""Placement prediction module for student records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# Resolve project root so paths work when this file lives in src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "placement_model.pkl"

FEATURE_COLUMNS = [
  "CGPA",
  "AptitudeScore",
  "CommunicationScore",
  "Internship",
  "Projects",
  "PythonSkill",
  "SQLSkill",
  "PowerBISkill",
]

PLACED_LABEL = 1
NOT_PLACED_LABEL = 0

_model_cache: Any | None = None


def _load_model() -> Any:
  """Load and cache the trained placement model from disk."""
  global _model_cache

  if _model_cache is not None:
    return _model_cache

  if not MODEL_PATH.is_file():
    raise FileNotFoundError(
      f"Model file not found at '{MODEL_PATH}'. "
      "Train the model first by running train_model.py."
    )

  try:
    _model_cache = joblib.load(MODEL_PATH)
  except Exception as exc:
    raise RuntimeError(f"Failed to load model from '{MODEL_PATH}': {exc}") from exc

  return _model_cache


def _validate_student_data(student_data: list) -> list[float]:
  """Validate input list length and convert values to numeric features."""
  if not isinstance(student_data, (list, tuple)):
    raise TypeError("student_data must be a list or tuple of feature values.")

  if len(student_data) != len(FEATURE_COLUMNS):
    raise ValueError(
      f"Expected {len(FEATURE_COLUMNS)} feature values, got {len(student_data)}. "
      f"Order: {', '.join(FEATURE_COLUMNS)}"
    )

  try:
    values = [float(value) for value in student_data]
  except (TypeError, ValueError) as exc:
    raise ValueError("All student feature values must be numeric.") from exc

  if not (0.0 <= values[3] <= 1.0):
    raise ValueError("Internship must be 0 or 1.")

  return values


def predict_placement(student_data: list) -> dict[str, str | float]:
  """
  Predict placement outcome for a single student.

  Args:
    student_data: List of features in order:
      CGPA, AptitudeScore, CommunicationScore, Internship,
      Projects, PythonSkill, SQLSkill, PowerBISkill

  Returns:
    Dictionary with prediction label and placement probability (%).
  """
  values = _validate_student_data(student_data)
  model = _load_model()

  features = pd.DataFrame([values], columns=FEATURE_COLUMNS)

  try:
    prediction_code = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
  except Exception as exc:
    raise RuntimeError(f"Model prediction failed: {exc}") from exc

  # Map probability to the positive (placed) class
  classes = list(model.classes_)
  if PLACED_LABEL in classes:
    placed_index = classes.index(PLACED_LABEL)
  else:
    placed_index = int(np.argmax(classes))

  placement_probability = round(float(probabilities[placed_index]) * 100, 2)
  prediction_label = "Placed" if prediction_code == PLACED_LABEL else "Not Placed"

  return {
    "prediction": prediction_label,
    "probability": placement_probability,
  }


if __name__ == "__main__":
  # Sample student: strong profile with internship and solid skills
  sample_student = [
    8.5,   # CGPA
    78.0,  # AptitudeScore
    72.0,  # CommunicationScore
    1,     # Internship
    3,     # Projects
    8,     # PythonSkill
    7,     # SQLSkill
    6,     # PowerBISkill
  ]

  try:
    result = predict_placement(sample_student)
    print("Sample student prediction:")
    print(result)
  except (FileNotFoundError, ValueError, TypeError, RuntimeError) as error:
    print(f"Prediction error: {error}")
