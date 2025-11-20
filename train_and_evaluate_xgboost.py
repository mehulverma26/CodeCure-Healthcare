import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import sys
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# --- Configuration ---
CSV_PATH = "Dataset_14-day_AA_depression_symptoms_mood_and_PHQ-9.csv"
SEVERITY_LABELS = ["Minimal (0)", "Mild (1)", "Moderate (2)", "Mod-Severe (3)", "Severe (4)"]
RISK_LABELS = ["Low Risk (0)", "High Risk (1)"]
SEVERITY_MAP = {0: "Minimal", 1: "Mild", 2: "Moderate", 3: "Mod-Severe", 4: "Severe"}
RISK_MAP = {0: "Low Risk", 1: "High Risk"}


# --- Data Preparation Functions ---

def compute_phq_sum(df, phq_cols):
    """Computes the sum of PHQ-9 items."""
    return df[phq_cols].sum(axis=1)

def map_severity_label(phq_sum):
    """Maps PHQ-9 sum to severity label (0-4)."""
    # 0–4 minimal, 5–9 mild, 10–14 moderate, 15–19 mod-severe, 20–27 severe
    if phq_sum < 5: return 0
    elif phq_sum < 10: return 1
    elif phq_sum < 15: return 2
    elif phq_sum < 20: return 3
    else: return 4

def load_and_prepare(csv_path, impute=True):
    """Loads, preprocesses data, and creates target labels."""
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: CSV file not found at {csv_path}. Please check the path.")
        sys.exit(1)

    phq_cols = [f"phq{i}" for i in range(1,10) if f"phq{i}" in df.columns]

    if impute:
        for c in phq_cols:
            # Impute missing PHQ items with the column mean
            df[c].fillna(df[c].mean(skipna=True), inplace=True)
            
    df["phq_sum"] = compute_phq_sum(df, phq_cols)
    
    extra_feats = []
    if "happiness.score" in df.columns:
        extra_feats.append("happiness.score")
    if "start.time" in df.columns:
        # Derive 'hour' feature from timestamp
        try:
            df["start.time"] = pd.to_datetime(df["start.time"])
            df["hour"] = df["start.time"].dt.hour
            extra_feats.append("hour")
        except:
            pass

    # Drop rows where PHQ items are still NaN (if not imputed or if other critical data is missing)
    df = df.dropna(subset=phq_cols + ["phq_sum"]).copy()
    
    df["severity_label"] = df["phq_sum"].apply(map_severity_label)
    df["high_risk"] = (df["severity_label"] >= 3).astype(int)

    features = phq_cols + extra_feats
    X = df[features].astype(float)
    y_sev = df["severity_label"].astype(int)
    y_risk = df["high_risk"].astype(int)

    return X, y_sev, y_risk, features, df

def train_model(X, y, params):
    """Scales features and trains the XGBClassifier."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Initialize XGBoost with parameters from args
    model = XGBClassifier(
        n_estimators=params.get("n_estimators", 300),
        learning_rate=params.get("learning_rate", 0.05),
        max_depth=params.get("max_depth", 5),
        subsample=params.get("subsample", 0.9),
        colsample_bytree=params.get("colsample_bytree", 0.9),
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42
    )
    model.fit(X_scaled, y)
    return model, scaler

# --- Plotting and Evaluation Functions ---

def plot_confusion_matrix(y_true, y_pred, title, filename, labels):
    """Generates and saves the Confusion Matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def plot_roc_curve(y_true, y_probs, title, filename):
    """Generates and saves the ROC Curve plot for binary classification."""
    fpr, tpr, thresholds = roc_curve(y_true, y_probs[:, 1])
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.4f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    
def evaluate_and_plot(model, scaler, X_test, y_test, name):
    """Evaluates the model, prints report, and generates plots."""
    Xs = scaler.transform(X_test)
    preds = model.predict(Xs)
    probs = model.predict_proba(Xs)
    
    print(f"\n--- Evaluation for {name} Classifier ---")
    print("Accuracy:", accuracy_score(y_test, preds))
    print("Classification Report:")
    print(classification_report(y_test, preds, digits=4))
    
    labels = SEVERITY_LABELS if name == "Severity" else RISK_LABELS
    plot_confusion_matrix(y_test, preds, f'{name} Confusion Matrix on 20% Test Set (XGB)', f'{name.lower().replace("-", "_")}_xgb_confusion_matrix.png', labels=labels)
    
    if name == "High-Risk":
        plot_roc_curve(y_test, probs, f'{name} ROC Curve on 20% Test Set (XGB)', f'{name.lower().replace("-", "_")}_xgb_roc_curve.png')

    return X_test, y_test, preds

def generate_sample_predictions(X_test_sev, y_test_sev, preds_sev, y_test_risk, preds_risk, df_original):
    """Generates a DataFrame with sample predictions for review."""
    sample_indices = X_test_sev.head(5).index
    
    y_test_sample_sev = y_test_sev.iloc[:5]
    preds_sample_sev = preds_sev[:5]
    y_test_sample_risk = y_test_risk.iloc[:5]
    preds_sample_risk = preds_risk[:5]
    
    sample_data = df_original.loc[sample_indices]
    
    output_df = sample_data[['phq_sum']].copy()
    
    output_df['True_Severity_Label'] = y_test_sample_sev.values
    output_df['Predicted_Severity_Label'] = preds_sample_sev
    output_df['True_High_Risk_Label'] = y_test_sample_risk.values
    output_df['Predicted_High_Risk_Label'] = preds_sample_risk
    
    output_df['True_Severity'] = output_df['True_Severity_Label'].map(SEVERITY_MAP)
    output_df['Predicted_Severity'] = output_df['Predicted_Severity_Label'].map(SEVERITY_MAP)
    output_df['True_Risk'] = output_df['True_High_Risk_Label'].map(RISK_MAP)
    output_df['Predicted_Risk'] = output_df['Predicted_High_Risk_Label'].map(RISK_MAP)
    
    return output_df[['phq_sum', 'True_Severity', 'Predicted_Severity', 'True_Risk', 'Predicted_Risk']]

# --- Main Execution Function ---

def main(args):
    print(f"Loading data from: {args.csv}")
    X, y_sev, y_risk, features, df_original = load_and_prepare(args.csv, impute=not args.no_impute)
    
    # Severity Classifier Training and Evaluation
    X_train, X_test_sev, y_train_sev, y_test_sev = train_test_split(
        X, y_sev, test_size=args.test_size, random_state=42, stratify=y_sev
    )
    print("\nTraining severity classifier (XGBoost)...")
    sev_model, sev_scaler = train_model(X_train, y_train_sev, vars(args))
    X_test_sev, y_test_sev, preds_sev = evaluate_and_plot(sev_model, sev_scaler, X_test_sev, y_test_sev, "Severity")

    # High-Risk Classifier Training and Evaluation
    X_train2, X_test_risk, y_train_risk, y_test_risk = train_test_split(
        X, y_risk, test_size=args.test_size, random_state=42, stratify=y_risk
    ) 
    print("\nTraining high-risk classifier (XGBoost)...")
    hr_model, hr_scaler = train_model(X_train2, y_train_risk, vars(args))
    X_test_risk, y_test_risk, preds_risk = evaluate_and_plot(hr_model, hr_scaler, X_test_risk, y_test_risk, "High-Risk")

    # Sample Prediction Output
    print("\n--- Generating Sample Prediction Output (5 Test Samples) ---")
    sample_output_df = generate_sample_predictions(
        X_test_sev, y_test_sev, preds_sev, y_test_risk, preds_risk, df_original
    )
    # This requires 'tabulate' package: pip install tabulate
    print(sample_output_df.to_markdown(index=False)) 

    sample_output_df.to_csv("sample_predictions_xgb.csv", index=False)
    print("\nSaved sample predictions to sample_predictions_xgb.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate depression severity and risk models using XGBoost.")
    parser.add_argument("--csv", type=str, default=CSV_PATH, help="Path to the CSV dataset.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proportion of data to use for testing.")
    parser.add_argument("--n-estimators", type=int, default=300, help="Number of boosting rounds (trees).")
    parser.add_argument("--learning-rate", type=float, default=0.05, help="Step size shrinkage used in update to prevent overfitting.")
    parser.add_argument("--max-depth", type=int, default=5, help="Maximum depth of a tree.")
    parser.add_argument("--subsample", type=float, default=0.9, help="Subsample ratio of the training instance.")
    parser.add_argument("--colsample-bytree", type=float, default=0.9, help="Subsample ratio of columns when constructing each tree.")
    parser.add_argument("--no-impute", action="store_true", help="Do not impute missing PHQ items.")
    args = parser.parse_args()
    main(args)