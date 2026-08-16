import sys
import pandas as pd
import joblib

def generate_predictions(classifier_name: str, source_csv: str, destination_csv: str):
    """
    Score a CSV of client records with a saved classifier pipeline.

    Args:
        classifier_name: Name of the classifier (e.g., 'RandomForest')
        source_csv: Path to the input CSV containing client features
        destination_csv: Path where the scored output will be written
    """

    # Load the saved classifier pipeline
    artifact_path = f"saved_models/{classifier_name}.joblib"
    fitted_pipeline = joblib.load(artifact_path)

    # Read the client records to score
    source_frame = pd.read_csv(source_csv)

    # Generate labels and confidence scores
    labels = fitted_pipeline.predict(source_frame)
    yes_scores = fitted_pipeline.predict_proba(source_frame)[:, 1]

    # Attach results to the frame
    source_frame["predicted_class"] = labels
    source_frame["subscription_probability"] = yes_scores

    # Persist the scored output
    source_frame.to_csv(destination_csv, index=False)

    print(f"✓ Scoring complete using {classifier_name}")
    print(f"  Source: {source_csv}")
    print(f"  Destination: {destination_csv}")
    print(f"  Records scored: {len(labels)}")
    print(f"  Predicted subscribers: {sum(labels == 'yes')}")
    print(f"  Predicted non-subscribers: {sum(labels == 'no')}")

if __name__ == "__main__":
    # Command line usage: python saved_models/inference.py <ModelName> <input.csv> <output.csv>
    if len(sys.argv) != 4:
        print("Usage: python saved_models/inference.py <ModelName> <input.csv> <output.csv>")
        print("Example: python saved_models/inference.py RandomForest test_data.csv predictions.csv")
        sys.exit(1)

    generate_predictions(sys.argv[1], sys.argv[2], sys.argv[3])
