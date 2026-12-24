
import os
import pandas as pd
import numpy as np

# ============================================================
# 1. 文件路径设置
# ============================================================

# 修改为你存放五折预测结果 CSV 文件的文件夹
PREDICTION_DIR = r"D:\Master SEU\02-thesis\00-Train models\five_folds\chouse_plots_xp3_70_10_20_lr1e-4"

# 文件名按实际情况修改
FOLD_FILES = {
    1: "densenet121_fold1_test_predictions.csv",
    2: "densenet121_fold2_test_predictions.csv",
    3: "densenet121_fold3_test_predictions.csv",
    4: "densenet121_fold4_test_predictions.csv",
    5: "densenet121_fold5_test_predictions.csv",
}

# ============================================================
# 2. Class index 与实际 Space ID 的映射
# ============================================================

class_to_space = {
    0: 1,  1: 2,  2: 3,  3: 4,  4: 5,  5: 6,
    6: 7,  7: 8,  8: 9,  9: 10, 10: 12, 11: 13,
    12: 15, 13: 16, 14: 17, 15: 18, 16: 20,
    17: 21, 18: 22, 19: 23, 20: 24, 21: 25,
    22: 27, 23: 28, 24: 29, 25: 30, 26: 31,
    27: 32, 28: 33, 29: 34, 30: 35, 31: 36,
    32: 37, 33: 38, 34: 39, 35: 40
}

# ============================================================
# 3. 空间拓扑邻接关系
#    根据你提供的 adjacentTo 关系建立
# ============================================================

adjacency = {
    1: [2, 7, 8],
    2: [1, 3, 6, 7, 8],
    3: [2, 4, 5, 6, 7],
    4: [3, 5, 6],
    5: [3, 4, 6, 11, 12],
    6: [2, 3, 4, 5, 7, 10, 11, 12],
    7: [1, 2, 3, 6, 8, 9, 10, 11],
    8: [1, 2, 7, 9, 10],
    9: [7, 8, 10, 15, 16],
    10: [6, 7, 8, 9, 11, 14, 15, 16],
    11: [5, 6, 7, 10, 12, 13, 14, 15],
    12: [5, 6, 11, 13, 14],
    13: [11, 12, 14, 19, 20],
    14: [10, 11, 12, 13, 15, 18, 19, 20],
    15: [9, 10, 11, 14, 16, 17, 18, 19],
    16: [9, 10, 15, 17, 18],
    17: [15, 16, 18, 23, 24],
    18: [14, 15, 16, 17, 19, 22, 23, 24],
    19: [13, 14, 15, 18, 20, 21, 22, 23],
    20: [13, 14, 19, 21, 22],
    21: [19, 20, 22, 27, 28],
    22: [18, 19, 20, 21, 23, 26, 27, 28],
    23: [17, 18, 19, 22, 24, 25, 26, 27],
    24: [17, 18, 23, 25, 26],
    25: [23, 24, 26, 31, 32],
    26: [22, 23, 24, 25, 27, 30, 31, 32],
    27: [21, 22, 23, 26, 28, 29, 30, 31],
    28: [21, 22, 27, 29, 30],
    29: [27, 28, 30, 35, 36],
    30: [26, 27, 28, 29, 31, 34, 35, 36],
    31: [25, 26, 27, 30, 32, 33, 34, 35],
    32: [25, 26, 31, 33, 34],
    33: [31, 32, 34, 39, 40],
    34: [30, 31, 32, 33, 35, 38, 39, 40],
    35: [29, 30, 31, 34, 36, 37, 38, 39],
    36: [29, 30, 35, 37, 38],
    37: [35, 36, 38],
    38: [34, 35, 36, 37, 39],
    39: [33, 34, 35, 38, 40],
    40: [33, 34, 39]
}

# ============================================================
# 4. 空间网格坐标：用于区分边邻接和对角邻接
# ============================================================

grid_layout = [
    [37, 38, 39, 40],
    [36, 35, 34, 33],
    [29, 30, 31, 32],
    [28, 27, 26, 25],
    [21, 22, 23, 24],
    [20, 19, 18, 17],
    [13, 14, 15, 16],
    [12, 11, 10, 9],
    [5, 6, 7, 8],
    [4, 3, 2, 1]
]

# Space ID -> (row, column)
space_coordinates = {
    space_id: (row, col)
    for row, row_values in enumerate(grid_layout)
    for col, space_id in enumerate(row_values)
}

# 检查网格布局是否与原有 adjacentTo 关系一致
for space_id in adjacency:

    r1, c1 = space_coordinates[space_id]

    expected_neighbors = set()

    for other_id, (r2, c2) in space_coordinates.items():

        dr = abs(r1 - r2)
        dc = abs(c1 - c2)

        if max(dr, dc) == 1:
            expected_neighbors.add(other_id)

    actual_neighbors = set(adjacency[space_id])

    if expected_neighbors != actual_neighbors:
        raise ValueError(
            f"Topology mismatch for Space {space_id}: "
            f"expected={sorted(expected_neighbors)}, "
            f"actual={sorted(actual_neighbors)}"
        )

print("Grid coordinates and adjacency relationships validated.")


# ============================================================
# 4. 计算单个数据集的评价指标
# ============================================================


def calculate_topology_metrics(df, fold_name="Overall"):

    y_true = df["y_true"].astype(int).to_numpy()
    y_pred = df["y_pred"].astype(int).to_numpy()

    valid_classes = set(class_to_space.keys())

    if not set(y_true).issubset(valid_classes):
        raise ValueError("Invalid class indices in y_true")

    if not set(y_pred).issubset(valid_classes):
        raise ValueError("Invalid class indices in y_pred")

    # Convert class index to actual Space ID
    true_spaces = np.array([class_to_space[x] for x in y_true])
    pred_spaces = np.array([class_to_space[x] for x in y_pred])

    correct = (true_spaces == pred_spaces)

    edge_errors = 0
    diagonal_errors = 0
    non_adjacent_errors = 0

    # Classify incorrect predictions
    for true, pred in zip(true_spaces, pred_spaces):

        if true == pred:
            continue

        r1, c1 = space_coordinates[true]
        r2, c2 = space_coordinates[pred]

        dr = abs(r1 - r2)
        dc = abs(c1 - c2)

        # Edge-adjacent: share one edge
        if (dr == 1 and dc == 0) or (dr == 0 and dc == 1):
            edge_errors += 1

        # Diagonal-adjacent: share one corner
        elif dr == 1 and dc == 1:
            diagonal_errors += 1

        # Neither edge-adjacent nor diagonal-adjacent
        else:
            non_adjacent_errors += 1

    total = len(y_true)
    total_errors = int((~correct).sum())

    adjacent_errors = edge_errors + diagonal_errors

    strict_accuracy = correct.mean()

    # Ratios among all incorrect predictions
    edge_ratio = edge_errors / total_errors if total_errors else 0
    diagonal_ratio = diagonal_errors / total_errors if total_errors else 0
    adjacent_ratio = adjacent_errors / total_errors if total_errors else 0
    non_adjacent_ratio = (
        non_adjacent_errors / total_errors if total_errors else 0
    )

    # Both edge and diagonal adjacency are accepted
    topology_acceptable = correct.sum() + adjacent_errors

    topology_aware_accuracy = topology_acceptable / total

    return {
        "Dataset": fold_name,
        "Samples": total,

        "Strict_Accuracy": strict_accuracy,

        "Total_Errors": total_errors,

        "Edge_Adjacent_Errors": edge_errors,
        "Edge_Adjacent_Error_Ratio": edge_ratio,

        "Diagonal_Adjacent_Errors": diagonal_errors,
        "Diagonal_Adjacent_Error_Ratio": diagonal_ratio,

        "Adjacent_Errors": adjacent_errors,
        "Adjacent_Confusion_Ratio": adjacent_ratio,

        "Non_Adjacent_Errors": non_adjacent_errors,
        "Non_Adjacent_Error_Ratio": non_adjacent_ratio,

        "Topology_Aware_Accuracy": topology_aware_accuracy
    }


# ============================================================
# 5. 读取五折预测结果并分别计算
# ============================================================

all_predictions = []
fold_results = []

for fold, filename in FOLD_FILES.items():

    file_path = os.path.join(PREDICTION_DIR, filename)

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Cannot find file: {file_path}")

    df = pd.read_csv(file_path)

    if not {"y_true", "y_pred"}.issubset(df.columns):
        raise ValueError(
            f"{filename} must contain y_true and y_pred columns"
        )

    result = calculate_topology_metrics(
        df,
        fold_name=f"Fold {fold}"
    )

    fold_results.append(result)
    all_predictions.append(df)

# ============================================================
# 6. 合并五折结果，计算整体 OOF 指标
# ============================================================

all_df = pd.concat(all_predictions, ignore_index=True)

overall_result = calculate_topology_metrics(
    all_df,
    fold_name="Overall OOF"
)

results_df = pd.DataFrame(fold_results + [overall_result])

# 百分比显示
percentage_columns = [
    "Strict_Accuracy",
    "Edge_Adjacent_Error_Ratio",
    "Diagonal_Adjacent_Error_Ratio",
    "Adjacent_Confusion_Ratio",
    "Non_Adjacent_Error_Ratio",
    "Topology_Aware_Accuracy"
]

for col in percentage_columns:
    results_df[col] = results_df[col] * 100

print("\n========== Topology-aware Evaluation Results ==========")
print(results_df.round(2).to_string(index=False))

# ============================================================
# 7. 保存结果
# ============================================================

output_path = os.path.join(
    PREDICTION_DIR,
    r"D:\Master SEU\02-thesis\00-Train models\five_folds\chouse_plots_xp3_70_10_20_lr1e-4\topology_aware_evaluation_results.csv"
)

results_df.to_csv(output_path, index=False)

print(f"\nResults saved to: {output_path}")
print(f"Total OOF samples: {len(all_df)}")
