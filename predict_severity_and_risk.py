import pandas as pd
import joblib
import argparse
from sklearn.preprocessing import StandardScaler
import sys
import numpy as np

# --- Configuration ---
SEVERITY_MAP = {0: "Minimal", 1: "Mild", 2: "Moderate", 3: "Moderately Severe", 4: "Severe"}
RISK_MAP = {0: "Low Risk", 1: "High Risk"}


# --- Utility Functions ---

def load_models(sev_path, risk_path):
    """Loads the saved model/scaler dictionaries."""
    try:
        sev_data = joblib.load(sev_path)
        risk_data = joblib.load(risk_path)
        print(f"Loaded Severity Model features: {sev_data['features']}")
        return sev_data, risk_data
    except FileNotFoundError as e:
        print(f"Error: Model file not found at {e.filename}. Please run the training script first to save the joblib files.")
        sys.exit(1)
    except KeyError:
        print("Error: Model files must contain 'model', 'scaler', and 'features' keys.")
        sys.exit(1)


def prepare_data_for_prediction(df, features_list, impute=True):
    """
    Prepares raw data for prediction by ensuring the correct features
    are present and processed (must match training preprocessing).
    """
    df = df.copy()
    
    # 1. Detect PHQ columns and handle imputation
    phq_cols = [f"phq{i}" for i in range(1,10) if f"phq{i}" in df.columns]

    if impute:
        for c in phq_cols:
            # Impute using mean of the prediction dataset (simplification)
            df[c].fillna(df[c].mean(skipna=True), inplace=True)
    
    # 2. Handle 'hour' feature derived from 'start.time'
    if "hour" in features_list and "start.time" in df.columns:
        if df["start.time"].dtype != 'datetime64[ns]':
            try:
                df["start.time"] = pd.to_datetime(df["start.time"], errors='coerce')
                df["hour"] = df["start.time"].dt.hour
            except:
                print("Warning: Could not derive 'hour' feature from 'start.time'. Filling with 0.")
                df["hour"] = 0
        
    # 3. Ensure all required features are present
    missing_cols = [f for f in features_list if f not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required features in the input data: {missing_cols}")
    
    # Extract feature matrix
    X = df[features_list].astype(float)
    return X

def predict_data(X, model_data):
    """Scales the data and makes predictions."""
    model = model_data["model"]
    scaler = model_data["scaler"]
    
    # Scale the features using the *training* scaler
    X_scaled = scaler.transform(X)
    
    # Make the prediction
    preds = model.predict(X_scaled)
    
    return preds

def main(args):
    # Load Models and Scalers
    sev_data, risk_data = load_models(args.sev_in, args.risk_in)
    
    # Load the new data for prediction
    print(f"\nLoading data from: {args.csv}")
    try:
        raw_df = pd.read_csv(args.csv)
    except FileNotFoundError:
        print(f"Error: CSV file not found at {args.csv}")
        return

    # --- Severity Prediction ---
    print("\n--- Severity Prediction ---")
    sev_features = sev_data["features"]
    X_sev = prepare_data_for_prediction(raw_df, sev_features, impute=not args.no_impute)
    sev_preds = predict_data(X_sev, sev_data)
    
    raw_df["predicted_severity_label"] = sev_preds
    raw_df["predicted_severity"] = raw_df["predicted_severity_label"].map(SEVERITY_MAP)
    
    # --- High-Risk Prediction ---
    print("\n--- High-Risk Prediction ---")
    risk_features = risk_data["features"]
    X_risk = prepare_data_for_prediction(raw_df, risk_features, impute=not args.no_impute)
    risk_preds = predict_data(X_risk, risk_data)

    raw_df["predicted_high_risk_label"] = risk_preds
    raw_df["predicted_high_risk"] = raw_df["predicted_high_risk_label"].map(RISK_MAP)

    # --- Final Output ---
    print("\n--- Predictions Complete ---")
    
    output_cols = ["predicted_severity", "predicted_high_risk"] + [c for c in raw_df.columns if c.startswith('phq')]
    print(raw_df[output_cols].head().to_markdown(index=False))

    if args.output:
        raw_df.to_csv(args.output, index=False)
        print(f"\nSaved all results to: {args.output}")

if __name__ == "__main__":
    # NOTE: To run this, you must first uncomment the 'joblib.dump' lines
    # and run the training script to save the model files!
    parser = argparse.ArgumentParser(description="Use trained models to predict depression severity and high-risk status.")
    parser.add_argument("--csv", type=str, required=True, help="Path to the new CSV data file for prediction.")
    parser.add_argument("--sev-in", type=str, default="severity_xgb.joblib", help="Path to the trained severity model file.")
    parser.add_argument("--risk-in", type=str, default="highrisk_xgb.joblib", help="Path to the trained high-risk model file.")
    parser.add_argument("--output", type=str, default="predictions_output.csv", help="Path to save the resulting CSV with predictions.")
    parser.add_argument("--no-impute", action="store_true", help="Do not impute missing PHQ items.")
    args = parser.parse_args()
    main(args)