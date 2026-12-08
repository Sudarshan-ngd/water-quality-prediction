"""Reusable inference helper for the trained water potability classifier."""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any
import joblib
import pandas as pd

FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.joblib"
DISCLAIMER = (
    "Educational model output only. This prediction is not laboratory evidence "
    "and must not be used to establish that water is safe to drink. Use qualified "
    "laboratory testing and applicable public-health guidance."
)

def predict_water_quality(
    ph: float | None, Hardness: float | None, Solids: float | None,
    Chloramines: float | None, Sulfate: float | None, Conductivity: float | None,
    Organic_carbon: float | None, Trihalomethanes: float | None, Turbidity: float | None,
    *, model_path: str | Path = MODEL_PATH,
) -> dict[str, Any]:
    """Predict the dataset label from nine values; None is median-imputed."""
    measurements = {
        "ph": ph, "Hardness": Hardness, "Solids": Solids,
        "Chloramines": Chloramines, "Sulfate": Sulfate,
        "Conductivity": Conductivity, "Organic_carbon": Organic_carbon,
        "Trihalomethanes": Trihalomethanes, "Turbidity": Turbidity,
    }
    row = pd.DataFrame([measurements], columns=FEATURES)
    model = joblib.load(model_path)
    predicted_class = int(model.predict(row)[0])
    potable_probability = float(model.predict_proba(row)[0][1])
    interpretation = "Potable label predicted" if predicted_class == 1 else "Non-potable label predicted"
    return {
        "predicted_class": predicted_class,
        "interpretation": interpretation,
        "potable_probability": potable_probability,
        "disclaimer": DISCLAIMER,
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Predict the dataset potability label.")
    parser.add_argument("--ph", type=float, required=True)
    parser.add_argument("--Hardness", type=float, required=True)
    parser.add_argument("--Solids", type=float, required=True)
    parser.add_argument("--Chloramines", type=float, required=True)
    parser.add_argument("--Sulfate", type=float, required=True)
    parser.add_argument("--Conductivity", type=float, required=True)
    parser.add_argument("--Organic_carbon", type=float, required=True)
    parser.add_argument("--Trihalomethanes", type=float, required=True)
    parser.add_argument("--Turbidity", type=float, required=True)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    result = predict_water_quality(
        args.ph, args.Hardness, args.Solids, args.Chloramines, args.Sulfate,
        args.Conductivity, args.Organic_carbon, args.Trihalomethanes,
        args.Turbidity, model_path=args.model,
    )
    print(f"Prediction: {result['interpretation']}")
    print(f"Potable class probability: {result['potable_probability']:.3f}")
    print(f"Disclaimer: {result['disclaimer']}")

if __name__ == "__main__":
    main()
