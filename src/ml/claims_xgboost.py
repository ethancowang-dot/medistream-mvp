"""XGBoost Claims Fraud/Risk Model — Train & Predict.

Trains a gradient-boosted tree model on Synthea claims data to predict
which claims are high-risk. Uses SHAP for per-prediction explanations.

Features (8 total):
  1. coverage_ratio       — healthcare_coverage / healthcare_expenses
  2. outstanding_amount   — claim outstanding amount ($)
  3. num_active_conditions — count of active (no stop_date) conditions
  4. num_prior_claims     — total prior claims for this patient
  5. has_diagnosis_match  — does claim diagnosis match an active condition?
  6. patient_age          — age in years
  7. income               — patient income
  8. payer_coverage_pct   — payer_coverage / total_claim_cost per encounter

Labels:
  Auto-generated using rule-based risk scoring (pseudo-labels).
  0 = normal (risk < 50), 1 = high-risk (risk >= 50)

Usage:
    # Step 1: Train the model
    PYTHONPATH=. .venv/bin/python -m src.ml.claims_xgboost --mode train

    # Step 2: Test prediction on a patient
    PYTHONPATH=. .venv/bin/python -m src.ml.claims_xgboost --mode predict --patient-id <ID>
"""

import argparse
import json
import logging
import pickle
from datetime import date
from pathlib import Path

import numpy as np

logger = logging.getLogger("medistream.claims_xgboost")

MODEL_DIR = Path("models/claims_xgboost")
MODEL_PATH = MODEL_DIR / "xgb_model.pkl"
FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.json"

FEATURE_NAMES = [
    "coverage_ratio",
    "outstanding_amount",
    "num_active_conditions",
    "num_prior_claims",
    "has_diagnosis_match",
    "patient_age",
    "income",
    "payer_coverage_pct",
]


# ── Feature Engineering ────────────────────────────────────────────────────


def _compute_age(birth_date) -> int:
    """Compute age from birth date."""
    if not birth_date:
        return 50  # default
    if isinstance(birth_date, str):
        try:
            birth_date = date.fromisoformat(birth_date[:10])
        except ValueError:
            return 50
    today = date.today()
    return today.year - birth_date.year - (
        (today.month, today.day) < (birth_date.month, birth_date.day)
    )


def extract_features_for_claim(
    patient: dict,
    conditions: list[dict],
    claims: list[dict],
    claim: dict,
    encounters: list[dict] | None = None,
) -> list[float]:
    """Extract 8 features for a single claim.

    Args:
        patient: Patient record dict.
        conditions: Patient's conditions.
        claims: All claims for this patient.
        claim: The specific claim being scored.
        encounters: Optional encounter records.

    Returns:
        List of 8 float features.
    """
    # 1. Coverage ratio
    coverage = float(patient.get("healthcare_coverage") or patient.get("healthcareCoverage") or 0)
    expenses = float(patient.get("healthcare_expenses") or patient.get("healthcareExpenses") or 0)
    coverage_ratio = coverage / max(expenses, 1.0)

    # 2. Outstanding amount
    outstanding = float(claim.get("outstanding_amount") or claim.get("outstandingAmount") or 0)

    # 3. Number of active conditions (no stop_date)
    active_conditions = [
        c for c in conditions
        if not c.get("stop_date") and not c.get("stopDate")
    ]
    num_active = len(active_conditions)

    # 4. Number of prior claims
    num_prior = len(claims)

    # 5. Diagnosis match (does claim ICD match any condition code?)
    diag_code = claim.get("diagnosis_code_1") or claim.get("diagnosisCode1") or ""
    condition_codes = [c.get("code", "") for c in conditions]
    has_match = 1.0 if diag_code in condition_codes else 0.0

    # 6. Patient age
    birth = patient.get("birth_date") or patient.get("birthDate")
    age = _compute_age(birth)

    # 7. Income
    income = float(patient.get("income") or 0)

    # 8. Payer coverage percentage (from encounters)
    if encounters:
        total_cost = sum(float(e.get("total_claim_cost") or e.get("totalClaimCost") or 0) for e in encounters)
        total_payer = sum(float(e.get("payer_coverage") or e.get("payerCoverage") or 0) for e in encounters)
        payer_pct = total_payer / max(total_cost, 1.0)
    else:
        payer_pct = coverage_ratio  # fallback

    return [
        coverage_ratio,
        outstanding,
        num_active,
        num_prior,
        has_match,
        age,
        income,
        payer_pct,
    ]


# ── Training ───────────────────────────────────────────────────────────────


def _compute_raw_risk(features: list[float]) -> float:
    """Compute a raw risk score from features alone (no base_score=50 bias).

    This is used ONLY for generating pseudo-labels, not for production scoring.
    Produces a 0-100 score based purely on the feature values.
    """
    coverage_ratio = features[0]
    outstanding = features[1]
    num_active = features[2]
    num_prior = features[3]
    has_match = features[4]
    age = features[5]
    income = features[6]
    payer_pct = features[7]

    score = 0.0

    # Low coverage ratio → higher risk
    if coverage_ratio < 0.5:
        score += 25
    elif coverage_ratio < 1.0:
        score += 10
    # High coverage → lower risk (no addition)

    # High outstanding amount → higher risk
    if outstanding > 20000:
        score += 25
    elif outstanding > 5000:
        score += 15
    elif outstanding > 1000:
        score += 5

    # No active conditions → suspicious
    if num_active == 0:
        score += 15
    elif num_active >= 3:
        score += 5  # complex patient

    # Many prior claims → higher risk
    if num_prior > 50:
        score += 15
    elif num_prior > 20:
        score += 5

    # No diagnosis match → higher risk
    if has_match == 0:
        score += 10

    # Extreme ages → slightly higher risk
    if age > 85 or age < 18:
        score += 5

    # Very low income → slightly higher risk
    if income < 10000:
        score += 5

    # Poor payer coverage → higher risk
    if payer_pct < 0.3:
        score += 10

    return min(100, score)


def generate_training_data() -> tuple[np.ndarray, np.ndarray]:
    """Generate training features and labels from Synthea DB.

    Labels are generated using feature-based risk scoring with a
    dynamic percentile threshold to ensure balanced classes (~30% high-risk).

    Returns:
        Tuple of (X features array, y labels array).
    """
    from src.data.models import Claim, Condition, Encounter, Patient
    from src.database import get_session_factory

    SessionFactory = get_session_factory()
    session = SessionFactory()

    try:
        patients = session.query(Patient).limit(200).all()
        print(f"📊 Processing {len(patients)} patients for feature extraction...")

        X_all = []
        raw_scores = []
        skipped = 0

        for i, patient in enumerate(patients):
            pid = patient.synthea_id

            # Get patient data
            conditions = session.query(Condition).filter(
                Condition.patient_synthea_id == pid
            ).all()
            claims = session.query(Claim).filter(
                Claim.patient_synthea_id == pid
            ).all()
            encounters = session.query(Encounter).filter(
                Encounter.patient_synthea_id == pid
            ).all()

            if not claims:
                skipped += 1
                continue

            # Convert ORM objects to dicts
            patient_dict = {
                "healthcare_coverage": patient.healthcare_coverage or 0,
                "healthcare_expenses": patient.healthcare_expenses or 0,
                "birth_date": patient.birth_date,
                "income": patient.income or 0,
            }
            conditions_dicts = [
                {"code": c.code, "description": c.description, "stop_date": c.stop_date}
                for c in conditions
            ]
            claims_dicts = [
                {
                    "diagnosis_code_1": c.diagnosis_code_1,
                    "procedure_code": c.procedure_code,
                    "outstanding_amount": c.outstanding_amount or 0,
                    "status": c.status,
                }
                for c in claims
            ]
            encounters_dicts = [
                {"total_claim_cost": e.total_claim_cost, "payer_coverage": e.payer_coverage}
                for e in encounters
            ]

            # Extract features for each claim
            for claim_dict in claims_dicts:
                features = extract_features_for_claim(
                    patient_dict, conditions_dicts, claims_dicts,
                    claim_dict, encounters_dicts,
                )
                X_all.append(features)
                raw_scores.append(_compute_raw_risk(features))

            if (i + 1) % 50 == 0:
                print(f"   Processed {i + 1}/{len(patients)} patients ({len(X_all)} claims)")

        X = np.array(X_all)
        scores = np.array(raw_scores)

        # Use 70th percentile as threshold → ~30% high-risk
        threshold = np.percentile(scores, 70)
        y = (scores >= threshold).astype(int)

        high_risk_pct = sum(y) / len(y) * 100
        print(f"✅ Extracted {len(X_all)} claim samples ({skipped} patients skipped — no claims)")
        print(f"   Score range: {scores.min():.0f} - {scores.max():.0f} | "
              f"Threshold (p70): {threshold:.0f} | "
              f"High-risk: {sum(y)} ({high_risk_pct:.1f}%)")

        return X, y

    finally:
        session.close()



def train_model():
    """Train XGBoost model and save to disk."""
    import xgboost as xgb
    from sklearn.metrics import classification_report
    from sklearn.model_selection import train_test_split

    print("🚀 Step 1: Generating training data from Synthea DB...")
    X, y = generate_training_data()

    if len(X) == 0:
        print("❌ No training data generated. Is Docker/Postgres running?")
        return

    print(f"\n📊 Dataset: {len(X)} samples, {sum(y)} high-risk ({sum(y)/len(y)*100:.1f}%)")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Train: {len(X_train)} | Test: {len(X_test)}")

    # Train XGBoost
    print("\n🚀 Step 2: Training XGBoost model...")
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=10,
    )

    # Evaluate
    print("\n📋 Step 3: Evaluation Report")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=["Normal", "High-Risk"]))

    # Feature importance
    print("🔍 Step 4: Feature Importance")
    importances = model.feature_importances_
    for name, imp in sorted(zip(FEATURE_NAMES, importances), key=lambda x: -x[1]):
        bar = "█" * int(imp * 40)
        print(f"   {name:25s} {imp:.4f} {bar}")

    # Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(FEATURE_NAMES_PATH, "w") as f:
        json.dump(FEATURE_NAMES, f)

    print(f"\n✅ Model saved to {MODEL_PATH}")

    # SHAP analysis
    print("\n🔍 Step 5: SHAP Explanation (sample)")
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test[:5])
        print("   Top SHAP features for first 3 test claims:")
        for i in range(min(3, len(X_test))):
            print(f"\n   Claim {i+1} (label={y_test[i]}, pred={y_pred[i]}):")
            sv = shap_values[i]
            # Sort by absolute SHAP value
            indices = np.argsort(np.abs(sv))[::-1]
            for idx in indices[:3]:
                direction = "↑ risk" if sv[idx] > 0 else "↓ risk"
                print(f"     {FEATURE_NAMES[idx]:25s} SHAP={sv[idx]:+.4f} ({direction})")
    except Exception as e:
        print(f"   ⚠️ SHAP analysis skipped: {e}")

    return model


# ── Prediction ─────────────────────────────────────────────────────────────


def load_model():
    """Load trained XGBoost model from disk."""
    import xgboost as xgb

    if not MODEL_PATH.exists():
        logger.warning("XGBoost model not found. Run training first.")
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict_claim_risk(features: list[float]) -> dict:
    """Predict risk for a single claim.

    Args:
        features: 8-element feature vector from extract_features_for_claim().

    Returns:
        Dict with probability, prediction, and SHAP explanation.
    """
    model = load_model()
    if model is None:
        return {"error": "Model not trained yet"}

    X = np.array([features])
    prob = float(model.predict_proba(X)[0][1])  # probability of high-risk
    pred = int(prob >= 0.5)

    result = {
        "risk_probability": round(prob, 4),
        "prediction": "high_risk" if pred else "normal",
        "features": dict(zip(FEATURE_NAMES, features)),
    }

    # SHAP explanation
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)[0]
        top_factors = []
        for idx in np.argsort(np.abs(sv))[::-1][:3]:
            top_factors.append({
                "feature": FEATURE_NAMES[idx],
                "shap_value": round(float(sv[idx]), 4),
                "direction": "increases risk" if sv[idx] > 0 else "decreases risk",
                "value": features[idx],
            })
        result["shap_explanation"] = top_factors
    except Exception:
        pass

    return result


# ── CLI ────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XGBoost Claims Risk Model")
    parser.add_argument("--mode", choices=["train", "predict"], required=True)
    parser.add_argument("--patient-id", help="Patient ID for prediction mode")
    args = parser.parse_args()

    if args.mode == "train":
        train_model()
    elif args.mode == "predict":
        print("Prediction mode requires FastAPI + GraphQL. Use via claims_reviewer.py.")
