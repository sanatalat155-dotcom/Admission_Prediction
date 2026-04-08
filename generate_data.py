import os

import numpy as np
import pandas as pd


def generate_synthetic_data(filename="student_scores.csv"):
    np.random.seed(42)
    num_samples = 200

    exam_1_scores = np.random.normal(loc=65, scale=15, size=num_samples)
    exam_2_scores = np.random.normal(loc=70, scale=12, size=num_samples)

    exam_1_scores = np.clip(exam_1_scores, 0, 100)
    exam_2_scores = np.clip(exam_2_scores, 0, 100)

    score_metric = (exam_1_scores + exam_2_scores) / 2
    z = (score_metric - 70) / 5
    prob_admission = 1 / (1 + np.exp(-z))

    admitted_numeric = np.random.binomial(1, prob_admission)
    admitted_labels = ["Yes" if value == 1 else "No" for value in admitted_numeric]

    df = pd.DataFrame(
        {
            "Exam_1_Score": np.round(exam_1_scores, 1),
            "Exam_2_Score": np.round(exam_2_scores, 1),
            "Admitted": admitted_labels,
        }
    )

    filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    df.to_csv(filepath, index=False)
    print(f"Generated {num_samples} records and saved to {filepath}")
    print(df.head())


if __name__ == "__main__":
    generate_synthetic_data()
