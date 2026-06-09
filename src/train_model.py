"""Train placement prediction model and save to disk."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/students.csv")
MODEL_PATH = Path("models/placement_model.pkl")
TARGET = "PlacementStatus"
RANDOM_SEED = 42


def main() -> None:
  df = pd.read_csv(DATA_PATH)

  X = df.drop(columns=[TARGET])
  y = df[TARGET]

  X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_SEED,
    stratify=y,
  )

  model = RandomForestClassifier(random_state=RANDOM_SEED)
  model.fit(X_train, y_train)

  y_pred = model.predict(X_test)
  accuracy = accuracy_score(y_test, y_pred)

  MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
  joblib.dump(model, MODEL_PATH)

  print(f"Training samples: {len(X_train)}")
  print(f"Test samples: {len(X_test)}")
  print(f"Accuracy: {accuracy:.2%}")
  print(f"Model saved -> {MODEL_PATH}")


if __name__ == "__main__":
  main()
