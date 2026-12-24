
import os
import pandas as pd
import numpy as np
from collections import defaultdict

# ============================================================
# 1. Configuration
# ============================================================

INPUT_DIR = r"D:\Master SEU\02-thesis\00-Train models\code_dataset\20261207\confusion_matrix\confusion_csv"

OUTPUT_DIR = os.path.join(INPUT_DIR, "confusion_analysis")

MODEL_FILES = {
    "DenseNet121": "densenet121_five_fold_confusion_matrix.csv",
    "ResNet50": "resnet50_five_fold_confusion_matrix.csv",
    "ResNet101": "resnet101_five_fold_confusion_matrix.csv",
    "EfficientNet-B4": "efficientnet_b4_five_fold_confusion_matrix.csv",
}

TOP_N = 10

# A directional error is considered notable if it appears
# in at least this many models.
MIN_MODEL_COUNT = 2

# ============================================================
# 2. Read and standardize confusion matrices
# ============================================================

def load_confusion_matrix(filepath):
    """
    Read a confusion matrix CSV.
    Rows: true labels
    Columns: predicted labels
    """

    df = pd.read_csv(filepath, index_col=0)

    # Convert row and column labels to strings
    df.index = df.index.astype(str).str.strip()
    df.columns = df.columns.astype(str).str.strip()

    # Convert all values to numeric
    df = df.apply(pd.to_numeric, errors="raise")

    # Ensure identical row and column labels
    if set(df.index) != set(df.columns):
        raise ValueError(
            f"Row and column labels do not match: {filepath}"
        )

    # Reorder columns to match row labels
    df = df.loc[df.index, df.index]

    # Check square matrix
    if df.shape[0] != df.shape[1]:
        raise ValueError(f"Matrix is not square: {filepath}")

    if (df.values < 0).any():
        raise ValueError(f"Negative values found: {filepath}")

    if not np.allclose(df.values, np.round(df.values)):
        raise ValueError(f"Non-integer counts found: {filepath}")

    return df


matrices = {}

for model_name, filename in MODEL_FILES.items():

    filepath = os.path.join(INPUT_DIR, filename)

    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)

    matrices[model_name] = load_confusion_matrix(filepath)

# Check that all models have the same labels
reference_labels = list(next(iter(matrices.values())).index)

for model_name, matrix in matrices.items():

    if set(matrix.index) != set(reference_labels):
        raise ValueError(
            f"Class labels differ in {model_name}"
        )

    matrices[model_name] = matrix.loc[
        reference_labels, reference_labels
    ]

print("Successfully loaded all confusion matrices.")
print("Number of classes:", len(reference_labels))


# ============================================================
# 3. Calculate directional misclassification statistics
# ============================================================

directional_records = []

for model_name, matrix in matrices.items():

    values = matrix.values
    labels = matrix.index.tolist()

    for i, true_label in enumerate(labels):

        row_total = values[i, :].sum()

        for j, predicted_label in enumerate(labels):

            if i == j:
                continue

            count = int(values[i, j])

            if count == 0:
                continue

            # Error rate for this true class
            class_error_rate = (
                count / row_total * 100
                if row_total > 0 else 0
            )

            directional_records.append({
                "Model": model_name,
                "True_Class": true_label,
                "Predicted_Class": predicted_label,
                "Error_Count": count,
                "True_Class_Total": int(row_total),
                "Class_Error_Rate_Percent":
                    round(class_error_rate, 2)
            })

directional_df = pd.DataFrame(directional_records)

# Sort each model's errors by count
directional_df = directional_df.sort_values(
    ["Model", "Error_Count"],
    ascending=[True, False]
)

# Top N errors for each model
top_errors = (
    directional_df
    .groupby("Model", group_keys=False)
    .head(TOP_N)
    .reset_index(drop=True)
)


# ============================================================
# 4. Cross-model directional error statistics
# ============================================================

cross_directional = (
    directional_df
    .groupby(
        ["True_Class", "Predicted_Class"],
        as_index=False
    )
    .agg(
        Model_Count=("Model", "nunique"),
        Total_Error_Count=("Error_Count", "sum"),
        Mean_Error_Count=("Error_Count", "mean"),
        Max_Error_Count=("Error_Count", "max")
    )
)

# Add individual model counts
for model_name in MODEL_FILES.keys():

    model_data = directional_df[
        directional_df["Model"] == model_name
    ][["True_Class", "Predicted_Class", "Error_Count"]]

    model_data = model_data.rename(
        columns={"Error_Count": model_name}
    )

    cross_directional = cross_directional.merge(
        model_data,
        on=["True_Class", "Predicted_Class"],
        how="left"
    )

    cross_directional[model_name] = (
        cross_directional[model_name].fillna(0).astype(int)
    )

cross_directional["Mean_Error_Count"] = (
    cross_directional["Mean_Error_Count"].round(2)
)

cross_directional = cross_directional.sort_values(
    ["Model_Count", "Total_Error_Count"],
    ascending=False
)

# Repeated errors across at least two models
repeated_directional = cross_directional[
    cross_directional["Model_Count"] >= MIN_MODEL_COUNT
].copy()


# ============================================================
# 5. Bidirectional class-pair statistics
# ============================================================

pair_records = []

labels = reference_labels

for i in range(len(labels)):

    for j in range(i + 1, len(labels)):

        class_a = labels[i]
        class_b = labels[j]

        model_counts = {}
        model_rates = {}

        total_bidirectional = 0

        for model_name, matrix in matrices.items():

            a_to_b = int(matrix.loc[class_a, class_b])
            b_to_a = int(matrix.loc[class_b, class_a])

            pair_count = a_to_b + b_to_a

            # Normalize by the number of true samples
            # belonging to the two classes.
            denominator = (
                int(matrix.loc[class_a].sum()) +
                int(matrix.loc[class_b].sum())
            )

            pair_rate = (
                pair_count / denominator * 100
                if denominator > 0 else 0
            )

            model_counts[model_name] = pair_count
            model_rates[model_name] = pair_rate

            total_bidirectional += pair_count

        models_present = sum(
            count > 0 for count in model_counts.values()
        )

        pair_records.append({
            "Class_A": class_a,
            "Class_B": class_b,
            "Model_Count": models_present,
            "Total_Bidirectional_Errors": total_bidirectional,
            "Mean_Bidirectional_Errors":
                total_bidirectional / len(MODEL_FILES),
            "Mean_Pair_Error_Rate_Percent":
                np.mean(list(model_rates.values())),
            **{
                f"{name}_Errors": count
                for name, count in model_counts.items()
            },
            **{
                f"{name}_Rate_Percent": round(rate, 2)
                for name, rate in model_rates.items()
            }
        })

pair_df = pd.DataFrame(pair_records)

pair_df = pair_df.sort_values(
    ["Model_Count", "Total_Bidirectional_Errors"],
    ascending=False
)

# Repeated bidirectional pairs
repeated_pairs = pair_df[
    pair_df["Model_Count"] >= MIN_MODEL_COUNT
].copy()


# ============================================================
# 6. Calculate overall matrix statistics
# ============================================================

overall_records = []

for model_name, matrix in matrices.items():

    values = matrix.values

    total_samples = int(values.sum())
    correct_samples = int(np.trace(values))
    error_samples = total_samples - correct_samples

    accuracy = (
        correct_samples / total_samples * 100
        if total_samples > 0 else 0
    )

    overall_records.append({
        "Model": model_name,
        "Total_Samples": total_samples,
        "Correct_Samples": correct_samples,
        "Error_Samples": error_samples,
        "Accuracy_Percent": round(accuracy, 2)
    })

overall_df = pd.DataFrame(overall_records)


# ============================================================
# 7. Export results
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

top_errors.to_csv(
    os.path.join(OUTPUT_DIR, "01_top_errors_per_model.csv"),
    index=False,
    encoding="utf-8-sig"
)

cross_directional.to_csv(
    os.path.join(OUTPUT_DIR, "02_cross_model_directional_errors.csv"),
    index=False,
    encoding="utf-8-sig"
)

repeated_directional.to_csv(
    os.path.join(OUTPUT_DIR, "03_repeated_directional_errors.csv"),
    index=False,
    encoding="utf-8-sig"
)

pair_df.to_csv(
    os.path.join(OUTPUT_DIR, "04_all_bidirectional_pairs.csv"),
    index=False,
    encoding="utf-8-sig"
)

repeated_pairs.to_csv(
    os.path.join(OUTPUT_DIR, "05_repeated_bidirectional_pairs.csv"),
    index=False,
    encoding="utf-8-sig"
)

overall_df.to_csv(
    os.path.join(OUTPUT_DIR, "06_overall_model_statistics.csv"),
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 8. Print key results
# ============================================================

print("\n========== OVERALL MODEL STATISTICS ==========")
print(overall_df.to_string(index=False))

print("\n========== TOP ERRORS FOR EACH MODEL ==========")

for model_name in MODEL_FILES.keys():

    print(f"\n--- {model_name} ---")

    subset = top_errors[
        top_errors["Model"] == model_name
    ]

    print(subset[
        [
            "True_Class",
            "Predicted_Class",
            "Error_Count",
            "Class_Error_Rate_Percent"
        ]
    ].to_string(index=False))


print("\n========== REPEATED DIRECTIONAL ERRORS ==========")

print(
    repeated_directional.head(30)[
        [
            "True_Class",
            "Predicted_Class",
            "Model_Count",
            "Total_Error_Count",
            "Mean_Error_Count"
        ]
    ].to_string(index=False)
)


print("\n========== REPEATED BIDIRECTIONAL PAIRS ==========")

print(
    repeated_pairs.head(30)[
        [
            "Class_A",
            "Class_B",
            "Model_Count",
            "Total_Bidirectional_Errors",
            "Mean_Pair_Error_Rate_Percent"
        ]
    ].to_string(index=False)
)


print("\nAll results saved to:")
print(OUTPUT_DIR)
