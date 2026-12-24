import os
import json
import torch
import timm
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.amp import GradScaler, autocast
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import classification_report
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from tqdm import tqdm
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import random
import numpy as np

# ===================== PATH CONFIG =====================
ANNOTATIONS_FILE = 'C:\\Users\\Xini Chai\\dataset\\metadata.json'
CHECKPOINTS_DIR = 'D:\\Master SEU\\02-thesis\\00-Train models\\five_folds\\chouse_checkpoints_exp3_70_10_20_lr1e-4'
PLOTS_DIR = 'D:\\Master SEU\\02-thesis\\00-Train models\\five_folds\\chouse_plots_xp3_70_10_20_lr1e-4'

os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# ======SEED=======
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# ====DATASET=====

class SpaceIDDataset(Dataset):
    def __init__(self, samples, transform=None, id2label=None):
        self.samples = samples
        self.transform = transform
        self.id2label = id2label

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]

        image_path = item['image_path']
        space_id = item['space_id']

        img = Image.open(image_path).convert("RGB")

        label = torch.tensor(
            self.id2label[space_id],
            dtype=torch.long
        )

        if self.transform:
            img = self.transform(img)

        return img, label
# ===================== Five block =====================


def build_blocked_folds(
    data,
    n_splits=5,
    val_offset=2,
    val_ratio=0.10,
    buffer_size=1,
    circular=True
):
    """
    基于视频时间顺序的连续区块划分。

    每个空间：
        1. 按 view_index 排序
        2. 分成 n_splits 个连续区块
        3. 当前折的一个完整区块作为 test
        4. 从另一个区块中间选取约 val_ratio 的连续图片作为 val
        5. 其余图片作为 train
        6. 在 train 与 val/test 的边界保留 buffer

    注意：
        circular=True 表示视频首尾视为相邻。
        这适用于相机完成一周环视且首尾位置连续的情况。
    """

    from collections import defaultdict
    import numpy as np

    # 按空间 ID 分组
    space_groups = defaultdict(list)

    for sample in data:
        space_id = sample['space_id']
        space_groups[space_id].append(sample)

    space_ids = sorted(space_groups.keys())

    # 每个空间内部按视频时间顺序排列
    for space_id in space_ids:
        space_groups[space_id].sort(
            key=lambda x: x['view_index']
        )

    folds = []

    for fold_idx in range(n_splits):

        train_samples = []
        val_samples = []
        test_samples = []

        # 每折分别处理每个空间
        for space_id in space_ids:

            samples = space_groups[space_id]

            # 分成连续的 n_splits 个区块
            blocks = np.array_split(samples, n_splits)
            blocks = [list(block) for block in blocks]

            # ----------------------------------
            # 1. 选择 Test 区块
            # ----------------------------------
            test_block_idx = fold_idx
            test_block = blocks[test_block_idx]

            test_samples.extend(test_block)

            # ----------------------------------
            # 2. 选择 Validation 区块
            # ----------------------------------
            # 与 Test 区块保持一定距离
            val_block_idx = (fold_idx + val_offset) % n_splits
            val_block = blocks[val_block_idx]

            # 每个空间目标约 10% 的图片用于验证
            val_count = max(
                1,
                round(len(samples) * val_ratio)
            )

            # 在 Validation 区块中间选取连续子区段
            start = (len(val_block) - val_count) // 2
            end = start + val_count

            val_segment = val_block[start:end]

            val_samples.extend(val_segment)

            # ----------------------------------
            # 3. 建立 Buffer 集合
            # ----------------------------------
            # 使用对象 id 标识样本，避免依赖文件路径字段
            buffer_ids = set()

            # Test 区块前后各排除 buffer_size 张图片
            prev_block_idx = (
                test_block_idx - 1
            ) % n_splits

            next_block_idx = (
                test_block_idx + 1
            ) % n_splits

            if circular or test_block_idx > 0:
                prev_block = blocks[prev_block_idx]

                for sample in prev_block[-buffer_size:]:
                    buffer_ids.add(id(sample))

            if circular or test_block_idx < n_splits - 1:
                next_block = blocks[next_block_idx]

                for sample in next_block[:buffer_size]:
                    buffer_ids.add(id(sample))

            # Validation 子区段前后各排除 buffer_size 张图片
            for sample in val_block[
                max(0, start - buffer_size):start
            ]:
                buffer_ids.add(id(sample))

            for sample in val_block[
                end:min(len(val_block), end + buffer_size)
            ]:
                buffer_ids.add(id(sample))

            # ----------------------------------
            # 4. 其余样本作为 Train
            # ----------------------------------
            test_ids = {id(x) for x in test_block}
            val_ids = {id(x) for x in val_segment}

            for sample in samples:

                sample_id = id(sample)

                if sample_id in test_ids:
                    continue

                if sample_id in val_ids:
                    continue

                if sample_id in buffer_ids:
                    continue

                train_samples.append(sample)

        folds.append({
            'fold': fold_idx + 1,
            'train': train_samples,
            'val': val_samples,
            'test': test_samples
        })

        print(
            f"Fold {fold_idx + 1}: "
            f"Train={len(train_samples)}, "
            f"Val={len(val_samples)}, "
            f"Test={len(test_samples)}"
        )

    return folds


from collections import Counter

def verify_folds(folds):

    test_counter = Counter()

    for fold_data in folds:

        fold_id = fold_data['fold']

        train = {
            (x['space_id'], x['view_index'])
            for x in fold_data['train']
        }

        val = {
            (x['space_id'], x['view_index'])
            for x in fold_data['val']
        }

        test = {
            (x['space_id'], x['view_index'])
            for x in fold_data['test']
        }

        # 检查每个集合内部是否有重复样本
        train_raw = [
            (x['space_id'], x['view_index'])
            for x in fold_data['train']
        ]
        val_raw = [
            (x['space_id'], x['view_index'])
            for x in fold_data['val']
        ]
        test_raw = [
            (x['space_id'], x['view_index'])
            for x in fold_data['test']
        ]

        assert len(train) == len(train_raw), \
            f"Fold {fold_id}: duplicate samples in Train"

        assert len(val) == len(val_raw), \
            f"Fold {fold_id}: duplicate samples in Validation"

        assert len(test) == len(test_raw), \
            f"Fold {fold_id}: duplicate samples in Test"

        # 检查三个集合之间是否交叉
        assert train.isdisjoint(val), \
            f"Fold {fold_id}: Train and Validation overlap"

        assert train.isdisjoint(test), \
            f"Fold {fold_id}: Train and Test overlap"

        assert val.isdisjoint(test), \
            f"Fold {fold_id}: Validation and Test overlap"

        # 记录每个 Test 样本出现次数
        test_counter.update(test)

        print(
            f"Fold {fold_id}: "
            f"Train={len(train)}, "
            f"Val={len(val)}, "
            f"Test={len(test)}: PASS"
        )

    # 检查每个样本是否恰好作为 Test 出现一次
    counts = Counter(test_counter.values())

    print("\n===== OOF Test Coverage =====")
    print("Total unique test samples:", len(test_counter))
    print("Test occurrence distribution:", dict(counts))

    assert all(count == 1 for count in test_counter.values()), \
        "Some samples do not appear exactly once in the five-fold Test sets."

    print("\nAll fold checks passed!")
# ===================== MODEL =====================
class SpaceClassifier(nn.Module):
    def __init__(self, backbone, num_classes, dropout=0.5):
        super().__init__()

        self.encoder = timm.create_model(backbone, drop_rate=0.2, pretrained=True, num_classes=0)
        self.feature_dim = self.encoder.num_features

        self.bn = nn.BatchNorm1d(self.feature_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x, return_feature=False):
        feat = self.encoder(x)
        feat = self.bn(feat)

        if return_feature:
            return feat

        return self.fc(self.dropout(feat))


# ===================== EARLY STOPPING =====================
class EarlyStopping:
    def __init__(self, patience=8, delta=0.0005, path='best.pth'):
        self.patience = patience
        self.delta = delta
        self.best_loss = None
        self.counter = 0
        self.early_stop = False
        self.path = path

    def __call__(self, val_loss, model):
        if self.best_loss is None or val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), self.path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

# ===================== TRANSFORM =====================
def get_train_transform(size):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.85, 1.0)),  # 🔥更强
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),  # 🔥更强
        transforms.RandomRotation(15),  # 🔥增加
        transforms.RandomAffine(0, translate=(0.1, 0.1)),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

def get_val_transform(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

#=====添加独立评价函数======
def evaluate_accuracy(model, dataloader, device):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total if total > 0 else 0

    return accuracy

# ===================== PLOT =====================
def plot_metrics(metrics, metric_names, epoch, plots_dir, model_name):
    os.makedirs(plots_dir, exist_ok=True)

    for metric_name in metric_names:

        train_metric = metrics.get(f'train_{metric_name}', [])
        val_metric = metrics.get(f'val_{metric_name}', [])

        if not train_metric or not val_metric:
            continue

        plt.figure(figsize=(12, 8))
        plt.plot(train_metric, label=f'Train {metric_name}')
        plt.plot(val_metric, label=f'Validation {metric_name}')
        plt.xlabel('Epoch')
        plt.ylabel(metric_name)
        plt.title(f'{model_name}: {metric_name} (Epoch {epoch})')
        plt.legend()
        plt.grid(True)

        save_path = os.path.join(
            plots_dir,
            f'{model_name}_{metric_name}_epoch_{epoch}.png'
        )

        plt.savefig(save_path)
        plt.close()

# =====CSV======
def save_metrics_to_csv(metrics, save_path):
    df = pd.DataFrame(metrics)
    df.to_csv(save_path, index=False)

# ===================== CONFUSION MATRIX =====================
def plot_confusion_matrix(y_true, y_pred, space_ids, save_path):

    num_classes = len(space_ids)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(num_classes))
    )

    # 按真实类别的样本数量进行行归一化
    cm_normalized = cm.astype(float) / np.maximum(
        cm.sum(axis=1, keepdims=True),
        1
    )

    plt.figure(figsize=(18, 16))

    plt.imshow(
        cm_normalized,
        interpolation='nearest',
        cmap='Blues',
        vmin=0,
        vmax=1
    )

    plt.title('Normalized Confusion Matrix')
    plt.colorbar(label='Proportion')

    tick_marks = np.arange(num_classes)

    plt.xticks(tick_marks,space_ids,rotation=90,fontsize=8)
    plt.yticks(tick_marks,space_ids,fontsize=8)
    plt.xlabel('Predicted Space ID')
    plt.ylabel('True Space ID')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    # 同时保存原始计数矩阵
    cm_df = pd.DataFrame(cm,index=space_ids,columns=space_ids)

    cm_csv_path = save_path.replace('.png', '.csv')
    cm_df.to_csv(cm_csv_path, index=True)

    print("Confusion matrix saved:", save_path)
    print("Confusion matrix counts saved:", cm_csv_path)

# ===================== MAIN =====================
def main():

    set_seed(42)

    # ====Dataset初始化之前======
    with open(ANNOTATIONS_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print("Total images:", len(data))
    required_fields = ['image_path','space_id','view_index','frame_index']

    for i, item in enumerate(data):
        for field in required_fields:
            if field not in item:
                raise ValueError(
                    f"Missing field '{field}' in sample {i}"
                )

    if len(data) != 2592:
        raise ValueError(
            f"Expected 2592 images, but found {len(data)}."
        )

    
    # ===== 提取有效 space_id =====
    space_ids = sorted(list(set(item['space_id'] for item in data)))
    # ===== 建立映射 =====
    id2label = {sid: idx for idx, sid in enumerate(space_ids)}
    label2id = {idx: sid for sid, idx in id2label.items()}
    num_classes = len(space_ids)

    print("Number of classes:", num_classes)
    print("Space IDs:", space_ids)


    # ===== 生成五折数据划分 =====
    assert len(space_ids) == 36, (
        f"Expected 36 space IDs, found {len(space_ids)}."
    )

    folds = build_blocked_folds(
        data=data,
        n_splits=5,
        val_offset=2,
        val_ratio=0.10,
        buffer_size=1,
        circular=True
    )

    # ===== Check five-fold splits =====

    all_test_paths = []

    for fold_idx, fold in enumerate(folds):

        train_paths = {x['image_path'] for x in fold['train']}
        val_paths = {x['image_path'] for x in fold['val']}
        test_paths = {x['image_path'] for x in fold['test']}

        # 1. 检查 Train / Val / Test 是否互斥
        assert train_paths.isdisjoint(val_paths), \
            f"Fold {fold_idx + 1}: Train and Val overlap."

        assert train_paths.isdisjoint(test_paths), \
            f"Fold {fold_idx + 1}: Train and Test overlap."

        assert val_paths.isdisjoint(test_paths), \
            f"Fold {fold_idx + 1}: Val and Test overlap."

        # 2. 统计每折样本数量
        train_n = len(train_paths)
        val_n = len(val_paths)
        test_n = len(test_paths)

        total = len(data)
        
        # 3. 输出每折数据比例
        print(
            f"\nFold {fold_idx + 1}: "
            f"Train={train_n} ({train_n / total:.2%}), "
            f"Val={val_n} ({val_n / total:.2%}), "
            f"Test={test_n} ({test_n / total:.2%}), "
            f"Excluded Buffer="
            f"{1 - (train_n + val_n + test_n) / total:.2%}"
        )

        # 4. 汇总五折测试集路径
        all_test_paths.extend(test_paths)

    # 5. 检查五折 Test 是否完整覆盖全部图片
    assert len(all_test_paths) == len(data), \
        f"Expected {len(data)} test samples, found {len(all_test_paths)}."

    assert len(set(all_test_paths)) == len(data), \
        "Some images appear in the test sets of multiple folds."

    print("\nFive-fold split validation passed.")
    print(f"Total images: {len(data)}")
    print(f"Total unique test images: {len(set(all_test_paths))}")

    # ===== End Check five-fold splits =====



    # ===== 保存划分结果，确保四个模型共用同一份数据 =====
    split_path = os.path.join(
        CHECKPOINTS_DIR,
        "blocked_5fold_splits.json"
        )

    split_records = {}

    for fold in folds:
        fold_id = str(fold['fold'])

        split_records[fold_id] = {
            split_name: [
                {
                    "image_path": item["image_path"],
                    "space_id": item["space_id"],
                    "view_index": item["view_index"],
                    "frame_index": item["frame_index"]
                }
                for item in fold[split_name]
            ]
            for split_name in ["train", "val", "test"]
        }

    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split_records, f, indent=2, ensure_ascii=False)

    print("Five-fold splits saved:", split_path)

    print("num_classes =", num_classes)
    print("space_ids =", space_ids)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #256
    # ===== BACKBONES =====
    backbones = ['efficientnet_b4','resnet50','resnet101'] #,'densenet121' 
    input_sizes = {'efficientnet_b4': 256,'resnet50': 256,'resnet101': 256} #,'densenet121': 256
    #5e-5
    param_grid = {'batch_size': [16], 'lr': [1e-4]} #3e-4

    # ===== Store out-of-fold test predictions =====
    oof_results = {backbone: {'y_true': [],'y_pred': []}
        for backbone in backbones
    }


    for fold in folds:
        fold_idx = fold['fold']

        for backbone in backbones:
            set_seed(42 + fold_idx)
            for params in ParameterGrid(param_grid):
                
                batch_size = params['batch_size']
                lr = params['lr']

                print(f"\nTraining {backbone} | bs={batch_size}, lr={lr}")

                #model = SpaceClassifier(backbone).to(device)
                model = SpaceClassifier(backbone, num_classes=num_classes).to(device)

                # 🔥 partial fine-tune简化先全部训练（更稳定）
                for param in model.encoder.parameters():
                    param.requires_grad = True

                optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)


                train_dataset = SpaceIDDataset(
                    samples=fold['train'],
                    transform=get_train_transform(input_sizes[backbone]),
                    id2label=id2label
                )

                val_dataset = SpaceIDDataset(
                    samples=fold['val'],
                    transform=get_val_transform(input_sizes[backbone]),
                    id2label=id2label
                )

                test_dataset = SpaceIDDataset(
                    samples=fold['test'],
                    transform=get_val_transform(input_sizes[backbone]),
                    id2label=id2label
                )

                # ===== DataLoader =====

                g = torch.Generator()
                g.manual_seed(42 + fold_idx)

                # 避免训练集最后一个batch只有1张图片
                drop_last = (len(train_dataset) % batch_size == 1)

                train_loader = DataLoader(
                    train_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                    num_workers=0, #4
                    pin_memory=(device.type == 'cuda'),
                    worker_init_fn=seed_worker,
                    generator=g,
                    drop_last=drop_last
                )

                val_loader = DataLoader(
                    val_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=0, #4
                    pin_memory=(device.type == 'cuda')
                )

                test_loader = DataLoader(
                    test_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=0, #4
                    pin_memory=(device.type == 'cuda')
                )
                # ===== DataLoader =====
                
                scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

                criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
                scaler = GradScaler("cuda",enabled=(device.type == "cuda"))

                save_name = (
                    f"{backbone}_fold{fold_idx}_"
                    f"bs{batch_size}_lr{lr}_best.pth"
                )

                early_stopping = EarlyStopping(
                    path=os.path.join(CHECKPOINTS_DIR, save_name)
                )

                # =====METRICS=====
                metrics = {
                    'train_loss': [], 'val_loss': [],
                    'train_accuracy': [], 'val_accuracy': [],
                    'train_precision': [], 'val_precision': [],
                    'train_recall': [], 'val_recall': [],
                    'val_f1': [], 'train_f1': []
                }

                # ===TRAIN=====
                for epoch in range(100): #修改为2

                    # ===== TRAIN =====
                    model.train()
                    total_loss, correct, total = 0, 0, 0
                    all_preds, all_labels = [], []

                    for imgs, labels in tqdm(train_loader):
                        imgs, labels = imgs.to(device), labels.to(device)

                        optimizer.zero_grad()
                        with autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                            outputs = model(imgs)
                            loss = criterion(outputs, labels)

                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()

                        total_loss += loss.item() * labels.size(0)
                        preds = outputs.argmax(1)

                        correct += (preds == labels).sum().item()
                        total += labels.size(0)

                        all_preds.extend(preds.cpu().numpy())
                        all_labels.extend(labels.cpu().numpy())

                    train_loss = total_loss / total
                    train_acc = correct / total
                    train_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
                    train_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
                    train_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)

                    # ===== VAL =====
                    model.eval()
                    total_loss, correct, total = 0, 0, 0
                    all_preds, all_labels = [], []

                    with torch.no_grad():
                        for imgs, labels in val_loader:
                            imgs, labels = imgs.to(device), labels.to(device)

                            outputs = model(imgs)
                            loss = criterion(outputs, labels)

                            total_loss += loss.item() * labels.size(0)
                            preds = outputs.argmax(1)

                            correct += (preds == labels).sum().item()
                            total += labels.size(0)

                            all_preds.extend(preds.cpu().numpy())
                            all_labels.extend(labels.cpu().numpy())

                    val_loss = total_loss / total
                    val_acc = correct / total
                    val_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
                    val_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
                    val_f1 = f1_score(all_labels, all_preds, average='macro',zero_division=0)

                    print(f"""
                    Epoch {epoch+1}
                    Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}
                    Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}
                    train Precision: {train_precision:.4f} | train Recall: {train_recall:.4f} 
                    Val Precision: {val_precision:.4f} | Val Recall: {val_recall:.4f} 
                    Train F1: {train_f1:.4f} | Val F1: {val_f1:.4f}
                    """)

                    metrics['train_loss'].append(train_loss)
                    metrics['val_loss'].append(val_loss)
                    metrics['train_accuracy'].append(train_acc)
                    metrics['val_accuracy'].append(val_acc)
                    metrics['train_precision'].append(train_precision)
                    metrics['train_recall'].append(train_recall)
                    metrics['val_precision'].append(val_precision)
                    metrics['val_recall'].append(val_recall)
                    metrics['train_f1'].append(train_f1)
                    metrics['val_f1'].append(val_f1)

                    # ===== SAVE CHECKPOINT =====
                    run_name = f"{backbone}_fold{fold_idx}"
                    ckpt_name = (f"{run_name}_bs{batch_size}_lr{lr}_epoch{epoch+1}.pth")

                    if (epoch + 1) % 10 == 0:
                        torch.save({
                            'model': model.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'metrics': metrics
                        }, os.path.join(CHECKPOINTS_DIR, ckpt_name))

                    # ===== Learning rate adjustment =====
                    scheduler.step(val_loss)

                    # ===== EARLY STOP =====
                    early_stopping(val_loss, model)

                    if early_stopping.early_stop:
                        print("Early stopping triggered")
                        break


                    # ===== PLOT =====
                    if (epoch + 1) % 10 == 0:
                        plot_metrics(
                            metrics,
                            ['loss','accuracy','precision','recall','f1'],
                            epoch+1,
                            PLOTS_DIR,
                            run_name
                        )
                    
                    # =====CSV====
                    csv_name = (f"{backbone}_fold{fold_idx}_bs{batch_size}_lr{lr}_metrics.csv")

                    if (epoch + 1) % 10 == 0:
                        save_metrics_to_csv(
                            metrics,
                            os.path.join(PLOTS_DIR, csv_name)
                        )
                    

            # ===== Load best validation checkpoint =====

            print(f"{backbone} Fold {fold_idx} Training finished")

            model.load_state_dict(torch.load(early_stopping.path,map_location=device))

            print(f"{backbone} Fold {fold_idx} Loaded best model")

            # ===== Train Accuracy Evaluation =====
            train_eval_dataset = SpaceIDDataset(
                samples=fold['train'],
                transform=get_val_transform(input_sizes[backbone]),
                id2label=id2label
            )

            train_eval_loader = DataLoader(
                train_eval_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=(device.type == 'cuda')
            )

            # 计算 Train Accuracy
            train_eval_acc = evaluate_accuracy(
                model,
                train_eval_loader,
                device
            )

            # 同时重新计算最佳模型的 Validation Accuracy
            best_val_acc = evaluate_accuracy(
                model,
                val_loader,
                device
            )

            print(
                f"Fold {fold_idx} | "
                f"Train Acc (eval): {train_eval_acc:.4f} | "
                f"Val Acc (best model): {best_val_acc:.4f}"
            )
            # ===== Train Accuracy Evaluation =====


            model.eval()

            # ===== Test prediction =====
            fold_y_true = []
            fold_y_pred = []

            with torch.no_grad():

                for imgs, labels in tqdm(
                    test_loader,
                    desc=f"Testing {backbone} Fold {fold_idx}"
                ):

                    imgs = imgs.to(device)
                    outputs = model(imgs)
                    preds = outputs.argmax(dim=1)

                    fold_y_true.extend(labels.cpu().numpy().tolist())
                    fold_y_pred.extend(preds.cpu().numpy().tolist())


            # ===== Save predictions for this fold =====
            oof_results[backbone]['y_true'].extend(fold_y_true)
            oof_results[backbone]['y_pred'].extend(fold_y_pred)

            fold_predictions = pd.DataFrame({
                'y_true': fold_y_true,
                'y_pred': fold_y_pred
            })

            prediction_path = os.path.join(PLOTS_DIR,f"{backbone}_fold{fold_idx}_test_predictions.csv")

            fold_predictions.to_csv(prediction_path, index=False)

            print(f"{backbone} Fold {fold_idx} "f"Test samples: {len(fold_y_true)}")
            print(f"{backbone} Fold {fold_idx} "f"Test accuracy: "f"{np.mean(np.array(fold_y_true) == np.array(fold_y_pred)):.4f}")

    # ====== Generate final five-fold confusion matrices ====
    for backbone in backbones:
        y_true = oof_results[backbone]['y_true']
        y_pred = oof_results[backbone]['y_pred']

        assert len(y_true) == 2592, (f"{backbone}: expected 2592 test predictions, "f"found {len(y_true)}.")

        assert len(y_pred) == 2592
        cm_path = os.path.join(
            PLOTS_DIR,
            f"{backbone}_five_fold_confusion_matrix.png"
        )

        plot_confusion_matrix(y_true=y_true,y_pred=y_pred,space_ids=space_ids,save_path=cm_path)

        # ===== Overall metrics from five-fold predictions =====
        overall_accuracy = np.mean(
            np.array(y_true) == np.array(y_pred)
        )

        overall_precision = precision_score(y_true,y_pred,average='macro',zero_division=0)
        overall_recall = recall_score(y_true,y_pred,average='macro',zero_division=0)
        overall_f1 = f1_score(y_true,y_pred,average='macro',zero_division=0)

        # Classification Report
        report = classification_report(
            y_true,
            y_pred,
            labels=list(range(36)),
            target_names=[str(x) for x in space_ids],
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(report).T

        report_df.to_csv(
            os.path.join(
                PLOTS_DIR,
                f"{backbone}_five_fold_classification_report.csv"
            ),
            encoding='utf-8-sig'
        )

        print(f"\n===== {backbone} Overall Five-fold Results =====")
        print(f"Accuracy:  {overall_accuracy:.4f}")
        print(f"Precision: {overall_precision:.4f}")
        print(f"Recall:    {overall_recall:.4f}")
        print(f"Macro F1:  {overall_f1:.4f}")

        # Save overall metrics
        overall_metrics = {'backbone': backbone,'accuracy': overall_accuracy,'macro_precision': overall_precision,'macro_recall': overall_recall,'macro_f1': overall_f1}
        metrics_path = os.path.join(PLOTS_DIR,f"{backbone}_five_fold_overall_metrics.csv")
        pd.DataFrame([overall_metrics]).to_csv(metrics_path,index=False)
        print("Overall metrics saved:", metrics_path)
        

if __name__ == "__main__":
    main()

    