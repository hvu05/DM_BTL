import argparse
import hashlib
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

# ================= CẤU HÌNH =================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Huấn luyện KNN (HOG) cho bộ SOHAS.")
    parser.add_argument(
        "--branch",
        choices=("direct", "padding"),
        default="padding",
        help="Nhánh HOG cần huấn luyện (mặc định: padding, giữ nguyên hành vi cũ).",
    )
    parser.add_argument("--npz", type=Path, help="Đường dẫn file HOG .npz (mặc định dataset/features/hog_<branch>.npz).")
    parser.add_argument("--output-dir", type=Path, help="Thư mục kết quả (mặc định outputs/knn_<branch>).")
    parser.add_argument(
        "--refit-best",
        action="store_true",
        help="Bỏ GridSearchCV: nạp best_params từ knn_summary.json sẵn có, fit lại trên train+val và đánh giá test.",
    )
    parser.add_argument(
        "--summary-in",
        type=Path,
        help="File summary chứa best_params khi dùng --refit-best (mặc định <output-dir>/knn_summary.json).",
    )
    return parser.parse_args()


ARGS = parse_args()
BRANCH = ARGS.branch
NPZ_PATH = ARGS.npz or Path(f"dataset/features/hog_{BRANCH}.npz")
OUTPUT_DIR = ARGS.output_dir or Path(f"outputs/knn_{BRANCH}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(random_state=SEED)),
        ("knn", KNeighborsClassifier(n_jobs=-1)),
    ])


def evaluate_and_save(model, X_test, y_test, class_names, suffix: str = "") -> dict:
    t_pred_start = time.perf_counter()
    y_pred = model.predict(X_test)
    pred_time = time.perf_counter() - t_pred_start

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    metrics = {
        "test_accuracy": round(float(acc), 4),
        "test_macro_f1": round(float(macro_f1), 4),
        "test_weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        "test_macro_precision": round(float(precision_score(y_test, y_pred, average="macro")), 4),
        "test_macro_recall": round(float(recall_score(y_test, y_pred, average="macro")), 4),
        "test_predict_time_sec": round(float(pred_time), 3),
        "ms_per_image_predict": round(float(pred_time / len(X_test) * 1000), 3),
    }

    report_dict = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(OUTPUT_DIR / f"knn_classification_report{suffix}.csv")
    print("\n=== BÁO CÁO TỪNG LỚP ===")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=4))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix — KNN ({BRANCH}) | Acc={acc*100:.2f}%, Macro-F1={macro_f1:.4f}")
    plt.xlabel("Nhãn dự đoán (Predicted)")
    plt.ylabel("Nhãn thực tế (True)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"knn_confusion_matrix{suffix}.png", dpi=200)
    plt.close()
    return metrics

# ================= 1. NẠP DỮ LIỆU =================
data = np.load(NPZ_PATH, allow_pickle=True)
X = data["X"]
y = data["y"]
split = data["split"]
class_names = [str(c) for c in data["class_names"]]

dev_mask = (split == "train") | (split == "val")
test_mask = split == "test"

X_dev, y_dev = X[dev_mask], y[dev_mask]
X_test, y_test = X[test_mask], y[test_mask]

print(f"Nhánh dữ liệu: {BRANCH}")
print(f"Tập phát triển (Train + Val cho 5-Fold CV): {X_dev.shape[0]} mẫu × {X_dev.shape[1]} đặc trưng")
print(f"Tập kiểm tra độc lập (Test): {X_test.shape[0]} mẫu")

# ================= 2. CHẾ ĐỘ FIT LẠI THAM SỐ ĐÃ CHỌN =================
if ARGS.refit_best:
    summary_in = ARGS.summary_in or (OUTPUT_DIR / "knn_summary.json")
    source_bytes = summary_in.read_bytes()
    source_summary = json.loads(source_bytes)
    best_params = source_summary["best_params"]

    best_model = build_pipeline()
    best_model.set_params(**best_params)

    t_fit_start = time.perf_counter()
    best_model.fit(X_dev, y_dev)
    train_time = time.perf_counter() - t_fit_start

    metrics = evaluate_and_save(best_model, X_test, y_test, class_names, suffix="_refit")
    refit_summary = {
        "branch": BRANCH,
        "mode": "refit_best_params",
        "best_params": best_params,
        "npz_path": str(NPZ_PATH),
        "split_counts": {name: int((split == name).sum()) for name in ("train", "val", "test")},
        "hog_config": json.loads(str(data["hog_config_json"])) if "hog_config_json" in data.files else None,
        "source_summary": str(summary_in),
        "source_summary_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_cv_best_macro_f1": source_summary.get("cv_best_macro_f1"),
        **metrics,
        "best_model_fit_time_sec": round(float(train_time), 3),
        "note": "Tham số lấy từ lần GridSearchCV gốc; các chỉ số test dưới đây được đo lại trong lần fit này.",
    }
    with open(OUTPUT_DIR / "knn_refit_summary.json", "w", encoding="utf-8") as f:
        json.dump(refit_summary, f, indent=2, ensure_ascii=False)
    joblib.dump(best_model, OUTPUT_DIR / f"knn_{BRANCH}_best.joblib")

    print("\n=== KẾT QUẢ REFIT (tham số từ summary gốc) ===")
    for k, v in refit_summary.items():
        print(f"{k}: {v}")
    print(f"\nĐã lưu model tại: {OUTPUT_DIR / f'knn_{BRANCH}_best.joblib'}")
    raise SystemExit(0)

# ================= 3. PIPELINE & K-FOLD CV =================
pipeline = build_pipeline()

param_grid = {
    "pca__n_components": [100, 200, 300],
    "knn__n_neighbors": [3, 5, 7, 11],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring="f1_macro",
    n_jobs=1,
    verbose=2,
    refit=True,
)

t0 = time.perf_counter()
grid_search.fit(X_dev, y_dev)
cv_total_time = time.perf_counter() - t0

best_model = grid_search.best_estimator_
print("\n=== THAM SỐ TỐT NHẤT (5-FOLD CV) ===")
print(grid_search.best_params_)
print(f"Best CV Macro-F1: {grid_search.best_score_:.4f}")
print(f"Tổng thời gian chạy GridSearchCV: {cv_total_time:.2f} giây")

cv_results_df = pd.DataFrame(grid_search.cv_results_)[
    ["params", "mean_test_score", "std_test_score", "mean_fit_time", "mean_score_time", "rank_test_score"]
].sort_values("rank_test_score")
cv_results_df.to_csv(OUTPUT_DIR / "knn_cv_results.csv", index=False)

# ================= 4. ĐÁNH GIÁ TRÊN TẬP TEST =================
t_fit_start = time.perf_counter()
best_model.fit(X_dev, y_dev)
train_time = time.perf_counter() - t_fit_start

metrics = evaluate_and_save(best_model, X_test, y_test, class_names)

summary = {
    "branch": BRANCH,
    "best_params": grid_search.best_params_,
    "cv_best_macro_f1": round(float(grid_search.best_score_), 4),
    **metrics,
    "best_model_fit_time_sec": round(float(train_time), 3),
}

with open(OUTPUT_DIR / "knn_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

joblib.dump(best_model, OUTPUT_DIR / f"knn_{BRANCH}_best.joblib")

print("\n=== KẾT QUẢ TRÊN TẬP TEST ===")
for k, v in summary.items():
    print(f"{k}: {v}")

print(f"\nĐã lưu toàn bộ kết quả tại: {OUTPUT_DIR}")
