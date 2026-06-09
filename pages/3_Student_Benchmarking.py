"""Student Benchmarking page."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "students.csv"


@st.cache_data
def load_students_dataset(data_path: str) -> pd.DataFrame:
    """Load and cache the student dataset from CSV."""
    return pd.read_csv(data_path)


def get_benchmarks(df: pd.DataFrame) -> dict[str, float]:
    """Calculate benchmark values using only placed students."""
    # Ensure PlacementStatus is numeric
    if df["PlacementStatus"].dtype == object:
        placement_labels = {"Placed": 1, "Not Placed": 0, "placed": 1, "not placed": 0}
        placed_df = df[df["PlacementStatus"].map(placement_labels) == 1]
    else:
        placed_df = df[df["PlacementStatus"] == 1]

    benchmarks = {
        "CGPA": placed_df["CGPA"].mean(),
        "AptitudeScore": placed_df["AptitudeScore"].mean(),
        "CommunicationScore": placed_df["CommunicationScore"].mean(),
        "Projects": placed_df["Projects"].mean(),
    }
    return benchmarks


def render_benchmarking_page() -> None:
    """Render the student benchmarking page."""
    st.title("🎯 Student Benchmarking")
    st.markdown(
        "Compare your profile against the average metrics of successfully placed students "
        "to identify areas for improvement."
    )

    try:
        if not DATA_PATH.is_file():
            st.error(f"Dataset not found at '{DATA_PATH}'.")
            return

        df = load_students_dataset(str(DATA_PATH))
        if df.empty:
            st.warning("The dataset file is empty.")
            return

        benchmarks = get_benchmarks(df)

        # Sidebar Inputs
        st.sidebar.header("📋 Your Profile")
        user_cgpa = st.sidebar.slider("CGPA", 0.0, 10.0, 7.5, 0.1)
        user_aptitude = st.sidebar.slider("Aptitude Score", 0, 100, 70, 1)
        user_communication = st.sidebar.slider("Communication Score", 0, 100, 70, 1)
        user_projects = st.sidebar.number_input("Number of Projects", 0, 10, 2)

        user_metrics = {
            "CGPA": user_cgpa,
            "AptitudeScore": user_aptitude,
            "CommunicationScore": user_communication,
            "Projects": user_projects,
        }

        # Comparison Metrics
        st.subheader("📊 Performance vs. Placed Benchmarks")
        col1, col2, col3, col4 = st.columns(4)

        above_count = 0
        below_count = 0
        recommendations = []

        metric_display_names = {
            "CGPA": "CGPA",
            "AptitudeScore": "Aptitude",
            "CommunicationScore": "Communication",
            "Projects": "Projects",
        }

        for i, (key, value) in enumerate(user_metrics.items()):
            benchmark = benchmarks[key]
            diff = value - benchmark
            display_name = metric_display_names[key]
            
            with [col1, col2, col3, col4][i]:
                st.metric(
                    label=display_name,
                    value=f"{value:.2f}" if isinstance(value, float) else str(value),
                    delta=f"{diff:+.2f} vs Avg" if isinstance(diff, float) else f"{diff:+} vs Avg",
                    delta_color="normal" if diff >= 0 else "inverse",
                )
                st.caption(f"Placed Avg: {benchmark:.2f}")
                
                if diff >= 0:
                    st.success("Above Benchmark")
                    above_count += 1
                else:
                    st.error("Below Benchmark")
                    below_count += 1
                    recommendations.append(
                        f"Improve **{display_name}** to match or exceed the placed student average of **{benchmark:.2f}**."
                    )

        st.markdown("---")

        # Summary Section
        st.subheader("📝 Summary Analysis")
        s_col1, s_col2 = st.columns(2)
        with s_col1:
            st.metric("Metrics Above Benchmark", above_count)
        with s_col2:
            st.metric("Metrics Below Benchmark", below_count)

        st.markdown("---")

        # Career Readiness Dashboard
        st.subheader("🚀 Career Readiness Dashboard")
        
        # Calculate Readiness Score
        # Each metric contributes 25% to the final score (capped at 25 per metric)
        total_score = 0
        variances = {}
        
        for key, value in user_metrics.items():
            benchmark = benchmarks[key]
            # Calculate percentage achievement (capped at 100% per metric for the score)
            achievement = min(value / benchmark, 1.0) if benchmark > 0 else 1.0
            total_score += achievement * 25
            
            # Calculate actual variance for strength/weakness identification
            variance = ((value - benchmark) / benchmark) * 100 if benchmark > 0 else 0
            variances[metric_display_names[key]] = variance

        # Determine Category
        if total_score >= 90:
            category = "Excellent"
            cat_color = "green"
        elif total_score >= 75:
            category = "Strong"
            cat_color = "blue"
        elif total_score >= 60:
            category = "Moderate"
            cat_color = "orange"
        else:
            category = "Needs Improvement"
            cat_color = "red"

        # Display Score and Progress
        d_col1, d_col2 = st.columns([1, 2])
        with d_col1:
            st.metric("Career Readiness Score", f"{total_score:.1f}/100")
            st.markdown(f"**Category:** :{cat_color}[{category}]")
        
        with d_col2:
            st.write("Readiness Progress")
            st.progress(total_score / 100)
            
        # Strongest and Weakest Areas
        strongest_area = max(variances, key=variances.get)
        weakest_area = min(variances, key=variances.get)
        
        sw_col1, sw_col2 = st.columns(2)
        with sw_col1:
            st.success(f"**Strongest Area:** {strongest_area}")
        with sw_col2:
            st.warning(f"**Weakest Area:** {weakest_area}")

        st.markdown("---")

        # Radar Chart Comparison
        st.subheader("🕸️ Profile Comparison: You vs Average Placed Student")
        st.markdown(
            "This visualization compares your profile against the average profile of successfully placed students."
        )

        categories = ["CGPA", "Aptitude", "Communication", "Projects"]
        
        # Normalize data for comparison (0-1 scale)
        # Using logical maximums for normalization: CGPA: 10, Scores: 100, Projects: 10
        user_vals = [
            user_cgpa / 10.0,
            user_aptitude / 100.0,
            user_communication / 100.0,
            user_projects / 10.0,
        ]
        avg_vals = [
            benchmarks["CGPA"] / 10.0,
            benchmarks["AptitudeScore"] / 100.0,
            benchmarks["CommunicationScore"] / 100.0,
            benchmarks["Projects"] / 10.0,
        ]
        
        # Prepare data for radar chart (repeat first value to close the circle)
        n_categories = len(categories)
        angles = [n / float(n_categories) * 2 * np.pi for n in range(n_categories)]
        angles += angles[:1]
        user_vals += user_vals[:1]
        avg_vals += avg_vals[:1]
        
        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        
        # Draw categories
        plt.xticks(angles[:-1], categories, color="grey", size=10)
        
        # Draw y-axis labels
        ax.set_rlabel_position(0)
        plt.yticks(
            [0.2, 0.4, 0.6, 0.8, 1.0],
            ["20%", "40%", "60%", "80%", "100%"],
            color="grey",
            size=7,
        )
        plt.ylim(0, 1.1)
        
        # Plot data
        ax.plot(angles, user_vals, linewidth=2, linestyle="solid", label="You", color="#1f77b4")
        ax.fill(angles, user_vals, color="#1f77b4", alpha=0.1)
        
        ax.plot(
            angles, avg_vals, linewidth=2, linestyle="solid", label="Avg Placed Student", color="#ff7f0e"
        )
        ax.fill(angles, avg_vals, color="#ff7f0e", alpha=0.1)
        
        plt.title("Profile Comparison: You vs Average Placed Student", size=14, y=1.1)
        plt.legend(loc="upper right", bbox_to_anchor=(0.1, 0.1))
        
        st.pyplot(fig)
        
        # Radar Insights Section
        st.markdown("### 📊 Quick Radar Insights")
        r_col1, r_col2 = st.columns(2)
        
        with r_col1:
            if user_communication > benchmarks["CommunicationScore"]:
                st.write("✅ Your communication score exceeds benchmark.")
            else:
                st.write("⚠️ Communication score is below benchmark.")
                
            if user_cgpa > benchmarks["CGPA"]:
                st.write("✅ Your CGPA exceeds the average placed student benchmark.")
            else:
                st.write("⚠️ Your CGPA is below the target benchmark.")

        with r_col2:
            if user_projects < benchmarks["Projects"]:
                st.write("⚠️ Project experience is below benchmark.")
            else:
                st.write("✅ Your project experience meets or exceeds benchmark.")
                
            if user_aptitude > benchmarks["AptitudeScore"]:
                st.write("✅ Your aptitude score is strong compared to benchmarks.")
            else:
                st.write("⚠️ Aptitude score is an area for potential improvement.")

        st.markdown("---")
        
        # Career Readiness Insights
        st.subheader("💡 Career Readiness Insights")
        insight_cols = st.columns(2)
        
        for i, (metric, var) in enumerate(variances.items()):
            with insight_cols[i % 2]:
                if var >= 0:
                    st.write(f"✅ Your **{metric}** exceeds placed student averages by **{var:.1f}%**.")
                else:
                    st.write(f"⚠️ Your **{metric}** is **{abs(var):.1f}%** below the benchmark; improvement recommended.")

        st.markdown("---")

        # Recommendation Section
        st.subheader("🎯 Strategic Recommendations")
        if not recommendations:
            st.balloons()
            st.success(
                "Congratulations! Your profile meets or exceeds all benchmarks for placed students. "
                "Maintain this performance to maximize your placement probability."
            )
        else:
            for rec in recommendations:
                st.write(f"- {rec}")
            st.info(
                "Prioritize improvements in areas marked 'Below Benchmark' to align your profile with successful candidates."
            )

    except Exception as error:
        st.error(f"Failed to load benchmarking data: {error}")


if __name__ == "__main__":
    render_benchmarking_page()
