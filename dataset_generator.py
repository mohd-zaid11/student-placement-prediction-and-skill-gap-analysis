"""Generate synthetic student placement dataset."""

from pathlib import Path

import numpy as np
import pandas as pd

N_RECORDS = 1000
OUTPUT_PATH = Path("data/students.csv")
RANDOM_SEED = 42


def generate_students(n: int = N_RECORDS, seed: int = RANDOM_SEED) -> pd.DataFrame:
  rng = np.random.default_rng(seed)

  cgpa = np.clip(rng.normal(7.5, 1.0, n), 5.5, 10.0).round(2)
  aptitude = np.clip(rng.normal(65, 15, n), 25, 98).round(1)
  communication = np.clip(
    aptitude * 0.35 + rng.normal(40, 12, n),
    20,
    98,
  ).round(1)

  internship_prob = 1 / (1 + np.exp(-(cgpa - 7.2) * 1.8 - (aptitude - 60) * 0.03))
  internship = (rng.random(n) < internship_prob).astype(int)

  projects = np.clip(
    np.round(rng.poisson(1.5 + (cgpa - 6.5) * 0.4 + internship * 0.8)),
    0,
    8,
  ).astype(int)

  skill_base = (cgpa - 5.5) / 4.5 * 6 + aptitude / 100 * 2
  python_skill = np.clip(
    np.round(skill_base + rng.normal(0, 1.5, n)),
    1,
    10,
  ).astype(int)
  sql_skill = np.clip(
    np.round(skill_base * 0.9 + projects * 0.25 + rng.normal(0, 1.4, n)),
    1,
    10,
  ).astype(int)
  powerbi_skill = np.clip(
    np.round(skill_base * 0.75 + communication / 100 * 2 + rng.normal(0, 1.6, n)),
    1,
    10,
  ).astype(int)

  # Placement driven by CGPA, internship, Python, SQL, and communication
  logit = (
    -1.6
    + 0.55 * (cgpa - 6.5)
    + 0.95 * internship
    + 0.24 * (python_skill - 5)
    + 0.20 * (sql_skill - 5)
    + 0.035 * (communication - 60)
    + 0.025 * (aptitude - 60)
    + 0.12 * projects
    + 0.08 * (powerbi_skill - 5)
  )
  placement_prob = 1 / (1 + np.exp(-logit))
  placement_status = (rng.random(n) < placement_prob).astype(int)

  return pd.DataFrame(
    {
      "CGPA": cgpa,
      "AptitudeScore": aptitude,
      "CommunicationScore": communication,
      "Internship": internship,
      "Projects": projects,
      "PythonSkill": python_skill,
      "SQLSkill": sql_skill,
      "PowerBISkill": powerbi_skill,
      "PlacementStatus": placement_status,
    }
  )


def main() -> None:
  df = generate_students()
  OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  df.to_csv(OUTPUT_PATH, index=False)
  print(f"Generated {len(df)} records -> {OUTPUT_PATH}")
  print(f"Placement rate: {df['PlacementStatus'].mean():.1%}")


if __name__ == "__main__":
  main()
