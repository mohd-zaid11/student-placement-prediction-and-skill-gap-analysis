"""Dataset analytics dashboard page."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "students.csv"

CORRELATION_COLUMNS = [
  "CGPA",
  "AptitudeScore",
  "CommunicationScore",
  "Internship",
  "Projects",
  "PythonSkill",
  "SQLSkill",
  "PowerBISkill",
  "PlacementStatus",
]

SKILL_COLUMNS = ["PythonSkill", "SQLSkill", "PowerBISkill", "Internship"]


@st.cache_data
def load_students_dataset(data_path: str) -> pd.DataFrame:
  """Load and cache the student dataset from CSV."""
  return pd.read_csv(data_path)


def build_correlation_dataframe(df: pd.DataFrame) -> pd.DataFrame:
  """Create a numeric dataframe for correlation analysis."""
  feature_columns = [column for column in CORRELATION_COLUMNS if column != "PlacementStatus"]
  correlation_df = df[feature_columns].copy()

  placement = df["PlacementStatus"]
  if placement.dtype == object:
    placement_labels = {
      "Placed": 1,
      "Not Placed": 0,
      "placed": 1,
      "not placed": 0,
    }
    correlation_df["PlacementStatus"] = placement.map(placement_labels)
  else:
    correlation_df["PlacementStatus"] = placement.apply(
      lambda value: 1 if int(value) == 1 else 0
    )

  return correlation_df


def get_placement_series(df: pd.DataFrame) -> pd.Series:
  """Return numeric placement status (1 = placed, 0 = not placed)."""
  placement = df["PlacementStatus"]
  if placement.dtype == object:
    placement_labels = {
      "Placed": 1,
      "Not Placed": 0,
      "placed": 1,
      "not placed": 0,
    }
    return placement.map(placement_labels)
  return placement.apply(lambda value: 1 if int(value) == 1 else 0)


def render_kpi_cards(df: pd.DataFrame) -> None:
  """Display key performance indicators at the top of the dashboard."""
  total_students = len(df)
  placement_rate = get_placement_series(df).mean() * 100
  average_cgpa = df["CGPA"].mean()
  internship_rate = df["Internship"].mean() * 100

  st.subheader("📌 Key Metrics")
  kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)

  with kpi_col1:
    st.metric(
      label="👨‍🎓 Total Students",
      value=f"{total_students:,}",
    )

  with kpi_col2:
    st.metric(
      label="🎯 Placement Rate",
      value=f"{placement_rate:.1f}%",
    )

  with kpi_col3:
    st.metric(
      label="📚 Average CGPA",
      value=f"{average_cgpa:.2f}",
    )

  with kpi_col4:
    st.metric(
      label="💼 Internship Rate",
      value=f"{internship_rate:.1f}%",
    )

  st.markdown("---")


def read_dataset_csv(data_path: Path) -> str | None:
  """Read CSV file contents safely for download."""
  try:
    if not data_path.is_file():
      return None
    return data_path.read_text(encoding="utf-8")
  except OSError:
    return None


def render_downloads_section() -> None:
  """Render dataset download section with safe file handling."""
  st.subheader("📥 Downloads")

  csv_data = read_dataset_csv(DATA_PATH)

  if csv_data is None:
    st.error("Dataset is unavailable. Unable to download `data/students.csv`.")
    st.markdown("---")
    return

  st.download_button(
    label="📥 Download Dataset CSV",
    data=csv_data,
    file_name="students.csv",
    mime="text/csv",
  )
  st.caption("Export the full student dataset used in this analytics dashboard.")
  st.markdown("---")


def render_placement_distribution_chart(df: pd.DataFrame) -> None:
  """Render placement status distribution using value counts."""
  placement_counts = df["PlacementStatus"].value_counts().sort_index()
  labels = ["Not Placed", "Placed"]

  fig, ax = plt.subplots(figsize=(6, 4))
  bars = ax.bar(labels, placement_counts.values, color=["#e74c3c", "#2ecc71"])
  ax.set_title("Placement Distribution")
  ax.set_xlabel("Placement Status")
  ax.set_ylabel("Number of Students")

  for bar, count in zip(bars, placement_counts.values):
    ax.text(
      bar.get_x() + bar.get_width() / 2,
      bar.get_height() + 5,
      str(count),
      ha="center",
      va="bottom",
      fontsize=10,
    )

  ax.set_ylim(0, max(placement_counts.values) * 1.1)
  fig.tight_layout()
  st.pyplot(fig)
  plt.close(fig)


def render_skill_distribution_chart(df: pd.DataFrame) -> None:
  """Render skill and internship count distributions."""
  fig, axes = plt.subplots(2, 2, figsize=(10, 8))
  axes = axes.flatten()

  for ax, column in zip(axes, SKILL_COLUMNS):
    counts = df[column].value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color="#3498db")
    ax.set_title(f"{column} Distribution")
    ax.set_xlabel(column)
    ax.set_ylabel("Count")

    for index, count in enumerate(counts.values):
      ax.text(index, count + max(counts.values) * 0.02, str(count), ha="center", fontsize=9)

  fig.suptitle("Skill & Internship Distributions", fontsize=14, y=1.02)
  fig.tight_layout()
  st.pyplot(fig)
  plt.close(fig)


def render_cgpa_placement_scatter(df: pd.DataFrame) -> None:
  """Render CGPA versus placement status scatter plot."""
  fig, ax = plt.subplots(figsize=(6, 4))
  jitter = (df.index % 7) * 0.02 - 0.06

  ax.scatter(
    df["CGPA"],
    df["PlacementStatus"] + jitter,
    alpha=0.5,
    c=df["PlacementStatus"].map({0: "#e74c3c", 1: "#2ecc71"}),
    edgecolors="none",
  )
  ax.set_title("CGPA vs Placement Status")
  ax.set_xlabel("CGPA")
  ax.set_ylabel("Placement Status")
  ax.set_yticks([0, 1])
  ax.set_yticklabels(["Not Placed", "Placed"])
  ax.grid(axis="x", linestyle="--", alpha=0.4)
  fig.tight_layout()
  st.pyplot(fig)
  plt.close(fig)


def render_correlation_heatmap(df: pd.DataFrame) -> None:
  """Render a correlation heatmap including placement status."""
  correlation_df = build_correlation_dataframe(df)
  correlation_matrix = correlation_df[CORRELATION_COLUMNS].corr()

  fig, ax = plt.subplots(figsize=(11, 8))
  sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5,
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    cbar_kws={"label": "Correlation Coefficient"},
    annot_kws={"size": 10, "weight": "bold"},
    ax=ax,
  )
  ax.set_title("Feature Correlation with Placement", fontsize=14, pad=12)
  ax.set_xlabel("Features")
  ax.set_ylabel("Features")
  ax.tick_params(axis="both", labelsize=10)
  fig.tight_layout()
  st.pyplot(fig)
  plt.close(fig)


def render_analytics_dashboard() -> None:
  """Render dataset analytics charts with graceful error handling."""
  try:
    if not DATA_PATH.is_file():
      raise FileNotFoundError(f"Dataset not found at '{DATA_PATH}'.")

    df = load_students_dataset(str(DATA_PATH))

    if df.empty:
      st.warning("The dataset file is empty. Add student records to view analytics.")
      return

    missing_columns = [
      column
      for column in CORRELATION_COLUMNS
      if column != "PlacementStatus" and column not in df.columns
    ]
    if "PlacementStatus" not in df.columns:
      missing_columns.append("PlacementStatus")
    if missing_columns:
      raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")

    st.caption(f"Loaded **{len(df):,}** student records from `data/students.csv`.")

    render_kpi_cards(df)
    render_downloads_section()

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
      st.subheader("Placement Overview")
      render_placement_distribution_chart(df)

    with chart_col2:
      st.subheader("CGPA vs Placement")
      render_cgpa_placement_scatter(df)

    st.subheader("Skill & Internship Distributions")
    render_skill_distribution_chart(df)

    st.subheader("Feature Correlation with Placement")
    render_correlation_heatmap(df)

  except FileNotFoundError as error:
    st.error(str(error))
  except pd.errors.EmptyDataError:
    st.error("The dataset file is empty or invalid.")
  except pd.errors.ParserError:
    st.error("Unable to parse the dataset. Please check the CSV format.")
  except ValueError as error:
    st.error(str(error))
  except Exception as error:
    st.error(f"Failed to load analytics data: {error}")


st.title("📊 Dataset Analytics Dashboard")
st.write("✅ Analytics page loaded")
st.markdown(
  "Explore placement trends, skill distributions, and feature correlations "
  "from the student dataset."
)

render_analytics_dashboard()
