
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Paths & Domain Constants Required by ML Functions
# ---------------------------------------------------------------------------
# Relative path ensures the same model file resolves locally and on Streamlit Cloud.
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "stacking_model.pkl"

TRAVEL_CLASSES = ["Economy", "Business", "First"]
FLIGHT_TYPES = ["Domestic", "International"]

# Maps UI display labels to internal passenger profile dictionary keys.
RATING_FIELD_MAP = {
    "Seat Comfort": "seat_comfort",
    "Inflight Service": "inflight_service",
    "Check-in Experience": "checkin_experience",
    "Cleanliness": "cleanliness",
}
SERVICE_RATINGS = list(RATING_FIELD_MAP.keys())

RATING_LABELS = {
    1: "Very Poor",
    2: "Poor",
    3: "Average",
    4: "Good",
    5: "Excellent",
}

# Demonstration presets only populate input fields; predictions are always computed by the model.
PRESETS = {
    "Excellent": {
        "travel_class": "Business",
        "flight_type": "International",
        "seat_comfort": 5,
        "inflight_service": 5,
        "checkin_experience": 5,
        "cleanliness": 5,
    },
    "Average": {
        "travel_class": "Economy",
        "flight_type": "Domestic",
        "seat_comfort": 3,
        "inflight_service": 3,
        "checkin_experience": 3,
        "cleanliness": 3,
    },
    "Poor": {
        "travel_class": "Economy",
        "flight_type": "International",
        "seat_comfort": 1,
        "inflight_service": 2,
        "checkin_experience": 2,
        "cleanliness": 1,
    },
}

# Actionable airline service descriptions paired with model-ranked improvement priorities.
RECOMMENDATION_MAP = {
    "Seat Comfort": "Improve seating ergonomics, legroom, and cushion support—especially on longer routes.",
    "Inflight Service": "Enhance cabin crew responsiveness, attentiveness, and service consistency.",
    "Check-in Experience": "Reduce check-in queue wait times with faster counter staffing and streamlined bag-drop.",
    "Cleanliness": "Strengthen cabin turnaround cleaning procedures and mid-flight washroom checks.",
}


# ---------------------------------------------------------------------------
# Model Loading & Input Preparation
# ---------------------------------------------------------------------------
def load_trained_model(model_path: Path | str = DEFAULT_MODEL_PATH):
    """
    Load the persisted StackingClassifier pipeline from disk using joblib.

    Parameters
    ----------
    model_path : Path | str
        Location of the saved stacking_model.pkl file.

    Returns
    -------
    sklearn.ensemble.StackingClassifier
        Fitted stacking ensemble containing Decision Tree, Random Forest,
        scaled KNN base pipelines, and a Logistic Regression final estimator.
    """
    # Loading the saved .pkl avoids retraining on every user interaction and guarantees
    # the web app uses the exact same trained model evaluated in ensemble_comparison.ipynb.
    # Preprocessing (imputation, one-hot encoding, and KNN scaling) lives inside each base
    # estimator's Pipeline, so raw passenger inputs are transformed automatically during predict().
    return joblib.load(Path(model_path))


def build_input_dataframe(profile: dict[str, Any]) -> pd.DataFrame:
    """
    Convert a passenger profile dictionary into a 1-row DataFrame matching training columns.

    Parameters
    ----------
    profile : dict[str, Any]
        Dictionary with keys travel_class, flight_type, seat_comfort,
        inflight_service, checkin_experience, and cleanliness.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame whose column names match X_train from training.
    """
    # Use the original CSV column names so the model can identify each input correctly.
    return pd.DataFrame(
        [
            {
                "Travel Class": profile["travel_class"],
                "Flight Type": profile["flight_type"],
                "Seat Comfort": int(profile["seat_comfort"]),
                "Inflight Service": int(profile["inflight_service"]),
                "Check-in Experience": int(profile["checkin_experience"]),
                "Cleanliness": int(profile["cleanliness"]),
            }
        ]
    )


# ---------------------------------------------------------------------------
# Core Prediction, Service Driver Analysis & Recommendations
# ---------------------------------------------------------------------------
def predict_passenger_satisfaction(model, profile: dict[str, Any]) -> tuple[int, float]:
    """
    Predict passenger satisfaction class and probability using the Stacking model.

    Parameters
    ----------
    model : StackingClassifier
        Loaded Scikit-learn stacking pipeline.
    profile : dict[str, Any]
        Passenger journey and 1–5 rating values.

    Returns
    -------
    tuple[int, float]
        (pred_class, prob_satisfied) where pred_class is 0 (Dissatisfied) or
        1 (Satisfied), and prob_satisfied is P(Satisfied = 1) in [0.0, 1.0].
    """
    input_df = build_input_dataframe(profile)

    # Class 0 represents Dissatisfied and Class 1 represents Satisfied (matching the
    # binary target in passenger_survey.csv).
    # predict() outputs the final binary class decision (0 or 1), while predict_proba()
    # returns [P(class=0), P(class=1)] from the Logistic Regression meta-learner's sigmoid output.
    pred_class = int(model.predict(input_df)[0])

    # Look up the index of class 1 dynamically in model.classes_ instead of assuming position 1.
    satisfied_idx = list(model.classes_).index(1)
    prob_satisfied = float(model.predict_proba(input_df)[0][satisfied_idx])
    return pred_class, prob_satisfied


def calculate_service_drivers(model, profile: dict[str, Any], base_prob: float) -> pd.DataFrame:
    """
    Estimate main service improvement drivers via single-feature what-if analysis.

    Each 1–5 service rating is raised individually to 5 while all other passenger
    inputs stay fixed, and the change in satisfaction probability is measured.

    Parameters
    ----------
    model : StackingClassifier
        Loaded Scikit-learn stacking pipeline.
    profile : dict[str, Any]
        Original passenger profile being analysed.
    base_prob : float
        Original satisfaction probability P(Satisfied = 1) before changes.

    Returns
    -------
    pd.DataFrame
        Ranked table showing current rating, target rating (5), percentage-point
        change (pp), and priority level for st.table().
    """
    # Percentage-point difference (pp) = (new_prob - original_prob) * 100.
    # For example, rising from 40% (0.40) to 65% (0.65) is a +25.00 pp change.
    # Using pp avoids confusion with relative percentage growth.
    rows = []
    for category, state_key in RATING_FIELD_MAP.items():
        current_rating = int(profile[state_key])
        if current_rating >= 5:
            # A rating already at the maximum (5) has zero additional improvement potential.
            delta_pp = 0.0
        else:
            modified_profile = dict(profile)
            modified_profile[state_key] = 5
            _, improved_prob = predict_passenger_satisfaction(model, modified_profile)
            delta_pp = (improved_prob - base_prob) * 100.0

        rows.append(
            {
                "Service Indicator": category,
                "Current Rating": current_rating,
                "Potential Improved Rating": 5,
                "Estimated Change (pp)": round(delta_pp, 2),
                "_raw_delta": delta_pp,
            }
        )

    drivers_df = (
        pd.DataFrame(rows)
        .sort_values(by=["_raw_delta", "Current Rating"], ascending=[False, True])
        .reset_index(drop=True)
    )

    # Assign practical priority labels honestly (including zero or negative model shifts).
    priorities = []
    positive_rank = 0
    for _, row in drivers_df.iterrows():
        delta = row["_raw_delta"]
        if row["Current Rating"] >= 5:
            priorities.append("No Further Rating Improvement (At 5)")
        elif delta < 0.0:
            priorities.append("Negative Model Estimate")
        elif delta == 0.0:
            priorities.append("No Estimated Gain")
        else:
            positive_rank += 1
            if positive_rank == 1 and delta >= 5.0:
                priorities.append("High Priority")
            elif delta >= 2.0:
                priorities.append("Medium Priority")
            else:
                priorities.append("Low Priority")

    drivers_df["Improvement Priority"] = priorities
    drivers_df["Estimated Change (pp)"] = drivers_df["Estimated Change (pp)"].map(lambda x: f"{x:+.2f} pp")
    return drivers_df.drop(columns=["_raw_delta"])


def generate_recommendations(drivers_df: pd.DataFrame, pred_class: int) -> list[str]:
    """
    Generate ordered service action items based on calculated improvement drivers.

    Parameters
    ----------
    drivers_df : pd.DataFrame
        Ranked table returned by calculate_service_drivers().
    pred_class : int
        Predicted class for the original profile (0=Dissatisfied, 1=Satisfied).

    Returns
    -------
    list[str]
        Markdown-formatted recommendation bullet strings tailored to this passenger.
    """
    # Select predefined service suggestions based on the predicted improvement for this passenger.
    recommendations = []
    for _, row in drivers_df.iterrows():
        priority = row["Improvement Priority"]
        if priority in {"High Priority", "Medium Priority", "Low Priority"}:
            category = row["Service Indicator"]
            recommendations.append(
                f"**{category}** ({int(row['Current Rating'])}/5 · {priority}): {RECOMMENDATION_MAP[category]}"
            )

    if not recommendations:
        if pred_class == 1:
            recommendations.append(
                "No positive improvement drivers identified—current service ratings already support a Satisfied outcome."
            )
        else:
            recommendations.append(
                "Raising individual ratings alone shows no positive estimated gain for this profile; review combined service factors."
            )
    return recommendations


def run_what_if_simulation(
    model,
    baseline_result: dict[str, Any],
    indicator: str,
    simulated_rating: int,
) -> dict[str, Any]:
    """
    Simulate changing one service rating from an analysed baseline passenger profile.

    Parameters
    ----------
    model : StackingClassifier
        Loaded Scikit-learn stacking pipeline.
    baseline_result : dict[str, Any]
        Stored prediction result containing baseline profile, pred_class, and prob_satisfied.
    indicator : str
        Service category selected in the What-if Simulator (e.g. 'Seat Comfort').
    simulated_rating : int
        Hypothetical rating between 1 and 5 to test.

    Returns
    -------
    dict[str, Any]
        Original vs revised probabilities (%), percentage-point difference (pp),
        and outcome transition metadata for dashboard display.
    """
    # Copy the original profile so changing a simulated rating does not change the saved inputs.
    sim_profile = dict(baseline_result["profile"])
    sim_profile[RATING_FIELD_MAP[indicator]] = int(simulated_rating)
    sim_pred_class, sim_prob = predict_passenger_satisfaction(model, sim_profile)

    orig_pct = baseline_result["prob_satisfied"] * 100.0
    sim_pct = sim_prob * 100.0
    diff_pp = sim_pct - orig_pct

    orig_label = "Satisfied" if baseline_result["pred_class"] == 1 else "Dissatisfied"
    sim_label = "Satisfied" if sim_pred_class == 1 else "Dissatisfied"
    is_zero_diff = abs(diff_pp) < 0.005

    return {
        "orig_pct": orig_pct,
        "sim_pct": sim_pct,
        "diff_pp": diff_pp,
        "orig_label": orig_label,
        "sim_label": sim_label,
        "sim_pred_class": sim_pred_class,
        "outcome_note": f"Changed from {orig_label}" if sim_label != orig_label else "Outcome unchanged",
        "is_zero_diff": is_zero_diff,
        "diff_marker": "diff-zero" if is_zero_diff else ("diff-pos" if diff_pp > 0 else "diff-neg"),
        "diff_tag": "No change" if is_zero_diff else ("Positive shift" if diff_pp > 0 else "Negative shift"),
    }


def compute_split_class_counts(df: pd.DataFrame, seed: int) -> dict[str, int]:
    """
    Reproduce the 80:20 stratified train-test class breakdown from the fixed seed.

    Parameters
    ----------
    df : pd.DataFrame
        Full passenger_survey.csv DataFrame.
    seed : int
        Random state (42) matching ensemble_comparison.ipynb.

    Returns
    -------
    dict[str, int]
        Sample counts for satisfied and dissatisfied passengers in train and test sets.
    """
    # Stratified splitting ensures both the 80% train set and 20% test set keep
    # approximately the same Satisfied/Dissatisfied class balance.
    X = df.drop(columns=["Satisfied"])
    y = df["Satisfied"].astype(int)
    _, _, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=seed)
    return {
        "train_total": int(len(y_train)),
        "train_satisfied": int((y_train == 1).sum()),
        "train_dissatisfied": int((y_train == 0).sum()),
        "test_total": int(len(y_test)),
        "test_satisfied": int((y_test == 1).sum()),
        "test_dissatisfied": int((y_test == 0).sum()),
    }
