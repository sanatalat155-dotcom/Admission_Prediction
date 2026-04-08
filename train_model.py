import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, "student_scores.csv")
    if not os.path.exists(dataset_path):
        print(f"Error: {dataset_path} not found. Run generate_data.py first.")
        return

    df = pd.read_csv(dataset_path)
    df["Admitted_Numeric"] = df["Admitted"].map({"Yes": 1, "No": 0})

    x_values = df[["Exam_1_Score", "Exam_2_Score"]]
    y_values = df["Admitted_Numeric"]

    x_train, x_test, y_train, y_test = train_test_split(
        x_values, y_values, test_size=0.2, random_state=42
    )

    model = LogisticRegression()
    model.fit(x_train, y_train)

    model_path = os.path.join(base_dir, "logistic_model.pkl")
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

    y_pred = model.predict(x_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print("Confusion Matrix:")
    print(cm)

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Admitted (0)", "Admitted (1)"],
        yticklabels=["Not Admitted (0)", "Admitted (1)"],
    )
    plt.title("Confusion Matrix: Student Admission Prediction")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()

    plot_path = os.path.join(base_dir, "confusion_matrix.png")
    plt.savefig(plot_path)
    print(f"Confusion matrix saved to {plot_path}")


if __name__ == "__main__":
    main()
