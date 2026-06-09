"""Model performance evaluation page."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
  accuracy_score,
  classification_report,
  confusion_matrix,
  f1_score,
  precision_score,
  recall_score,
)

# Constants
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "placement_model.pkl"
DATA_PATH = PROJECT_ROOT / "data" / "students.csv"
TARGET_COLUMN = "PlacementStatus"


@st.cache_resource
def load_model(path: Path):
  """Load the trained machine learning model."""
  if not path.exists():
    return None
  return joblib.load(path)


@st.cache_data
def load_data(path: Path):
  """Load the dataset used for evaluation."""
  if not path.exists():
    return None
  return pd.read_csv(path)


def render_performance_page():
  st.set_page_config(page_title="Model Performance", page_icon="📈", layout="wide")

  st.title("📈 Model Performance Evaluation")
  st.markdown(
    "Detailed technical breakdown of the machine learning model's predictive accuracy and reliability."
  )

  # 1. Load Resources
  model = load_model(MODEL_PATH)
  df = load_data(DATA_PATH)

  if model is None:
    st.error(f"❌ Model not found at `{MODEL_PATH}`. Please run `src/train_model.py` first.")
    return

  if df is None:
    st.error(f"❌ Dataset not found at `{DATA_PATH}`. Please run `dataset_generator.py` first.")
    return

  try:
    # 2. Prepare Data
    X = df.drop(columns=[TARGET_COLUMN])
    y_true = df[TARGET_COLUMN]

    # 3. Generate Predictions
    y_pred = model.predict(X)

    # 4. Calculate Metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    # 5. Model Summary Section
    st.header("📋 Model Summary")
    summary_col1, summary_col2, summary_col3 = st.columns(3)
    with summary_col1:
      st.write("**Model Type:** Random Forest Classifier")
    with summary_col2:
      st.write(f"**Dataset Size:** {len(df)} records")
    with summary_col3:
      st.write(f"**Number of Features:** {X.shape[1]}")
    st.markdown("---")

    # 6. KPI Cards
    st.header("🎯 Key Performance Indicators")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Accuracy", f"{accuracy:.1%}")
    kpi2.metric("Precision", f"{precision:.1%}")
    kpi3.metric("Recall", f"{recall:.1%}")
    kpi4.metric("F1 Score", f"{f1:.2f}")
    st.markdown("---")

    # 7. Visualizations
    col_left, col_right = st.columns(2)

    with col_left:
      st.subheader("Confusion Matrix")
      cm = confusion_matrix(y_true, y_pred)
      fig, ax = plt.subplots(figsize=(8, 6))
      sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Placed", "Placed"],
        yticklabels=["Not Placed", "Placed"],
        ax=ax,
      )
      ax.set_xlabel("Predicted Label")
      ax.set_ylabel("True Label")
      st.pyplot(fig)
      plt.close(fig)
      st.caption("Visual representation of correct and incorrect predictions per category.")

    with col_right:
      st.subheader("Classification Report")
      report_dict = classification_report(
        y_true,
        y_pred,
        target_names=["Not Placed", "Placed"],
        output_dict=True,
      )
      report_df = pd.DataFrame(report_dict).transpose()
      # Clean up formatting for display
      st.dataframe(report_df.style.format(precision=2), use_container_width=True)
      st.info(
        "**Precision**: Accuracy of positive predictions.\n\n"
        "**Recall**: Ability to find all positive instances.\n\n"
        "**F1 Score**: Harmonic mean of Precision and Recall."
      )

    st.markdown("---")

    # 8. Feature Importance
    st.header("📊 Feature Importance Analysis")
    st.markdown(
      "Identification of the most influential factors driving student placement predictions."
    )

    try:
      if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        feature_names = X.columns.tolist()

        feature_imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
        feature_imp_df = feature_imp_df.sort_values(by="Importance", ascending=False).reset_index(
          drop=True
        )

        col_chart, col_table = st.columns([2, 1])

        with col_chart:
          fig, ax = plt.subplots(figsize=(10, 6))
          sns.barplot(
            x="Importance",
            y="Feature",
            data=feature_imp_df,
            palette="viridis",
            ax=ax,
          )
          ax.set_title("Relative Feature Importance")
          ax.set_xlabel("Importance Score")
          ax.set_ylabel("Student Attributes")
          st.pyplot(fig)
          plt.close(fig)

        with col_table:
          st.markdown("##### Importance Values")
          st.dataframe(
            feature_imp_df.style.format({"Importance": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
          )

      else:
        st.warning("The loaded model does not support feature importance extraction.")

    except Exception as feat_err:
      st.error(f"Failed to extract feature importance: {feat_err}")

  except Exception as e:
    st.error(f"An error occurred during evaluation: {e}")
    st.exception(e)


if __name__ == "__main__":
  render_performance_page()
