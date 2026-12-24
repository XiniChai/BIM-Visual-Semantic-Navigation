
import os
import json
import csv
import torch
import timm
import torch.nn as nn

from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from collections import Counter, defaultdict


# ================= MODEL =================
class SpaceClassifier(nn.Module):
    def __init__(self, backbone, num_classes, dropout=0.4):
        super().__init__()

        self.encoder = timm.create_model(
            backbone,
            pretrained=False,
            num_classes=0,
            drop_rate=0.1
        )

        self.feature_dim = self.encoder.num_features
        self.bn = nn.BatchNorm1d(self.feature_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x):
        feat = self.encoder(x)
        feat = self.bn(feat)
        return self.fc(self.dropout(feat))


# ================= TRANSFORM =================
def get_transform(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])


# ================= INFERENCE FOR A SINGLE DIRECTORY =================
def normalize_space_id(x):
    return int(str(x).strip())


def predict_directory(
    model,
    image_dir,
    transform,
    device,
    label2id,
    desc=""
):
    """
    对单个空间目录中的所有图片进行预测。

    返回：
    1. predictions: 每张图片的详细预测结果
    2. fusion_results: 三种融合方法的结果
    """

    image_paths = sorted([
        os.path.join(image_dir, f)
        for f in os.listdir(image_dir)
        if f.lower().endswith(('.jpg', '.png', '.jpeg'))
    ])

    if not image_paths:
        print(f"警告：目录 {image_dir} 中没有图片文件，已跳过。")
        return [], None

    model.eval()

    predictions = []
    all_probs = []

    votes = Counter()
    confidence_scores = Counter()

    with torch.no_grad():

        for path in tqdm(image_paths, desc=desc):

            img = Image.open(path).convert("RGB")
            img = transform(img).unsqueeze(0).to(device)

            outputs = model(img)
            probs = torch.softmax(outputs, dim=1)

            # 完整类别概率向量
            prob_vector = probs[0].cpu()

            # Top-1 prediction
            pred_label = torch.argmax(probs, dim=1).item()
            confidence = probs[0, pred_label].item()

            # 转换为真实 Space ID
            space_id = str(label2id[pred_label])

            # 保存完整概率
            all_probs.append(prob_vector)

            # Method 1: Majority Voting
            votes[space_id] += 1

            # Method 2: Confidence-weighted Voting
            confidence_scores[space_id] += confidence

            # 保存单张图片预测结果
            image_result = {
                "image_file": os.path.basename(path),
                "predicted_space_id": space_id,
                "confidence": confidence,
                "probabilities": prob_vector.tolist()
            }

            predictions.append(image_result)

    # ==================================
    # Method 1: Majority Voting
    # ==================================

    final_vote = votes.most_common(1)[0][0]

    # ==================================
    # Method 2: Confidence-weighted Voting
    # ==================================

    final_confidence = max(
        confidence_scores,
        key=confidence_scores.get
    )

    # ==================================
    # Method 3: Probability Averaging
    # ==================================

    mean_probs = torch.stack(all_probs).mean(dim=0)

    final_label = torch.argmax(mean_probs).item()
    final_probability = mean_probs[final_label].item()

    final_prob = str(label2id[final_label])

    # ==================================
    # Top-3 Probability Results
    # Based on Probability Averaging
    # ==================================

    top_k = min(3, len(mean_probs))

    top_probs, top_indices = torch.topk(
        mean_probs,
        k=top_k
    )

    top_candidates = []

    for rank, (prob, idx) in enumerate(
        zip(top_probs, top_indices),
        start=1
    ):
        sid = str(label2id[idx.item()])

        top_candidates.append({
            "space_id": sid,
            "probability": prob.item(),
            "rank": rank
        })

    # ==================================
    # Display Results
    # ==================================

    total = len(predictions)

    print("\n========== Robot Decision ==========")
    print(f"Directory: {os.path.basename(image_dir)}")
    print(f"Number of images: {total}")

    print("\n[Method 1: Majority Voting]")
    for sid, count in votes.most_common():
        print(
            f"Space {sid}: {count}/{total} "
            f"({count / total:.2%})"
        )

    print(f"Final Space ID: {final_vote}")

    print("\n[Method 2: Confidence-weighted Voting]")
    for sid, score in confidence_scores.most_common():
        print(f"Space {sid}: {score:.4f}")

    print(f"Final Space ID: {final_confidence}")

    print("\n[Method 3: Probability Averaging]")
    for item in top_candidates:
        print(
            f"Space {item['space_id']}: "
            f"{item['probability']:.4f}"
        )

    print(
        f"Final Space ID: {final_prob}, "
        f"Probability: {final_probability:.4f}"
    )

    fusion_results = {
        "majority_voting": final_vote,
        "confidence_voting": final_confidence,
        "probability_averaging": final_prob,
        "probability_confidence": final_probability,
        "top_candidates": top_candidates,
        "num_images": total
    }

    return predictions, fusion_results


# ================= BATCH PROCESSING =================
def batch_predict_and_save(
    base_dir,
    space_ids,
    model,
    transform,
    device,
    label2id,
    output_dir
):
    """
    批量测试多个空间目录。

    输出三个 CSV：
    1. image_predictions.csv
       每张图片的预测结果和全部类别概率。

    2. group_fusion_results.csv
       每个空间组的三种融合结果。

    3. group_fusion_summary.csv
       三种融合方法的总体准确率。
    """

    os.makedirs(output_dir, exist_ok=True)

    all_image_predictions = []
    all_group_results = []
    all_top3_predictions = []

    # ==================================
    # Process Each Space Directory
    # ==================================

    for sid in space_ids:

        folder_name = f"space_id_{sid}"
        image_dir = os.path.join(base_dir, folder_name)

        if not os.path.isdir(image_dir):
            print(f"警告：目录不存在，跳过 {image_dir}")
            continue

        print(f"\n处理目录: {image_dir}")

        predictions, fusion_results = predict_directory(
            model=model,
            image_dir=image_dir,
            transform=transform,
            device=device,
            label2id=label2id,
            desc=f"预测 {folder_name}"
        )

        if not predictions or fusion_results is None:
            continue

        # ==================================
        # Save Image-level Results
        # ==================================

        for result in predictions:

            row = {
                "folder": folder_name,
                "true_space_id": str(sid),
                "image_file": result["image_file"],
                "predicted_space_id": result["predicted_space_id"],
                "confidence": result["confidence"]
            }

            # 保存全部类别概率
            for idx, prob in enumerate(result["probabilities"]):
                class_sid = str(label2id[idx])
                row[f"prob_space_{class_sid}"] = prob

            all_image_predictions.append(row)

        
        # ==================================
        # Save Group-level Fusion Results
        # ==================================

        true_sid = str(sid)

        majority_pred = fusion_results["majority_voting"]
        confidence_pred = fusion_results["confidence_voting"]
        probability_pred = fusion_results["probability_averaging"]

        # Normalize Space IDs before comparison
        true_sid_normalized = normalize_space_id(true_sid)

        group_result = {
            "folder": folder_name,
            "true_space_id": true_sid,
            "num_images": fusion_results["num_images"],

            "majority_voting_prediction": majority_pred,
            "majority_voting_correct": int(
                normalize_space_id(majority_pred)
                == true_sid_normalized
            ),

            "confidence_voting_prediction": confidence_pred,
            "confidence_voting_correct": int(
                normalize_space_id(confidence_pred)
                == true_sid_normalized
            ),

            "probability_averaging_prediction": probability_pred,
            "probability_averaging_correct": int(
                normalize_space_id(probability_pred)
                == true_sid_normalized
            ),

            "probability_averaging_confidence":
                fusion_results["probability_confidence"]
        }

        # ==================================
        # Save Top-3 candidates from
        # probability averaging
        # ==================================

        for item in fusion_results["top_candidates"]:

            # 保存到 group_fusion_results.csv
            rank = item["rank"]

            group_result[f"top{rank}_space_id"] = item["space_id"]
            group_result[f"top{rank}_probability"] = item["probability"]

            # 单独收集 Top-3 候选结果
            all_top3_predictions.append({
                "scan_id": f"scan_{sid}",
                "true_space_id": true_sid,
                "candidate_space": item["space_id"],
                "probability": item["probability"],
                "rank": rank
            })

        all_group_results.append(group_result)

    # ==================================
    # Save Image-level CSV
    # ==================================

    if all_image_predictions:

        image_csv = os.path.join(
            output_dir,
            "image_predictions.csv"
        )

        fieldnames = list(all_image_predictions[0].keys())

        with open(
            image_csv,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(all_image_predictions)

        print(f"\n单张图像预测结果已保存: {image_csv}")

    # ==================================
    # Save Group-level Top-3 CSV
    # ==================================

    if all_top3_predictions:

        top3_csv = os.path.join(
            output_dir,
            "cnn_top3_predictions.csv"
        )

        top3_fieldnames = [
            "scan_id",
            "true_space_id",
            "candidate_space",
            "probability",
            "rank"
        ]

        with open(
            top3_csv,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=top3_fieldnames
            )

            writer.writeheader()
            writer.writerows(all_top3_predictions)

        print(
            f"\n空间组 Top-3 候选结果已保存: {top3_csv}"
        )

    # ==================================
    # Save Group-level CSV
    # ==================================

    if all_group_results:

        group_csv = os.path.join(
            output_dir,
            "group_fusion_results.csv"
        )

        fieldnames = list(all_group_results[0].keys())

        with open(
            group_csv,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(all_group_results)

        print(f"空间组融合结果已保存: {group_csv}")

    # ==================================
    # Calculate Overall Group Accuracy
    # ==================================

    if all_group_results:

        total_groups = len(all_group_results)

        methods = {
            "Majority Voting": "majority_voting_correct",
            "Confidence-weighted Voting":
                "confidence_voting_correct",
            "Probability Averaging":
                "probability_averaging_correct"
        }

        summary_results = []

        print("\n========== Overall Fusion Summary ==========")
        print(f"Total valid groups: {total_groups}")

        for method_name, column in methods.items():

            correct = sum(
                row[column] for row in all_group_results
            )

            accuracy = correct / total_groups

            print(
                f"{method_name}: "
                f"{correct}/{total_groups} "
                f"({accuracy:.2%})"
            )

            summary_results.append({
                "method": method_name,
                "total_groups": total_groups,
                "correct_groups": correct,
                "incorrect_groups": total_groups - correct,
                "accuracy": accuracy
            })

        # Save Summary CSV
        summary_csv = os.path.join(
            output_dir,
            "group_fusion_summary.csv"
        )

        with open(
            summary_csv,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            fieldnames = [
                "method",
                "total_groups",
                "correct_groups",
                "incorrect_groups",
                "accuracy"
            ]

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(summary_results)

        print(f"\n总体融合评价已保存: {summary_csv}")

    else:
        print("没有生成有效预测结果。")


# ================= MAIN =================
def main():

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    print(f"使用设备: {device}")

    # ==================================
    # Configuration
    # ==================================

    base_dir = (
        r"D:\Master SEU\02-thesis\00-Train models"
        r"\space_test\Full_perspective"
    )

    # 注意：这里保留你原代码中的 8 个空间目录
    space_ids = [
        "05", "08", "09", "17",
        "22", "32", "33", "36"
    ]

    model_path = (
        r"D:\Master SEU\02-thesis\00-Train models"
        r"\five_folds\chouse_checkpoints_exp3_70_10_20_lr1e-4"
        r"\densenet121_fold5_bs16_lr0.0001_best.pth"
    )

    mapping_path = (
        r"D:\Master SEU\02-thesis\00-Train models"
        r"\code_dataset\20261207\label_mapping.json"
    )

    output_dir = (
        r"D:\Master SEU\02-thesis\00-Train models"
        r"\five_folds\chouse_plots_xp3_70_10_20_lr1e-4\densenet121"
        r"\fold5_fusion_test_results"
    )

    backbone = 'densenet121'
    input_size = 256 #224

    # ==================================
    # Load Label Mapping
    # ==================================

    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    label2id = {
        int(k): str(v)
        for k, v in mapping["label2id"].items()
    }

    num_classes = len(label2id)

    print(f"类别数量: {num_classes}")
    print(f"Label mapping: {label2id}")

    # ==================================
    # Load Model
    # ==================================

    model = SpaceClassifier(
        backbone,
        num_classes
    ).to(device)

    checkpoint = torch.load(
        model_path,
        map_location=device
    )

    model.load_state_dict(checkpoint)
    model.eval()

    print("模型加载成功")

    # ==================================
    # Transform
    # ==================================

    transform = get_transform(input_size)

    # ==================================
    # Batch Prediction and Saving
    # ==================================

    batch_predict_and_save(
        base_dir=base_dir,
        space_ids=space_ids,
        model=model,
        transform=transform,
        device=device,
        label2id=label2id,
        output_dir=output_dir
    )


if __name__ == "__main__":
    main()
