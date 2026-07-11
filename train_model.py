
import argparse
import pickle
import json

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

from feature_engineering import FeatureEngineer  # noqa: F401 (مستخدم داخل build_preprocessing_pipeline)

# ملاحظة: النسخة الأصلية استخدمت imbalanced-learn (SMOTE) لموازنة الفئات.
# هذه النسخة تستخدم random oversampling يدوي (بدون مكتبات خارجية إضافية)
# لتفادي الاعتماد على مكتبة قد لا تكون متوفرة في كل بيئة نشر.


def random_oversample(X, y, random_state=42):
    """يوازن الفئات عن طريق تكرار عينات الفئة الأقلية عشوائيًا حتى تتساوى الأعداد."""
    rng = np.random.RandomState(random_state)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()

    idx_list = []
    for cls, cnt in zip(classes, counts):
        cls_idx = np.where(y == cls)[0]
        if cnt < max_count:
            extra_idx = rng.choice(cls_idx, size=max_count - cnt, replace=True)
            cls_idx = np.concatenate([cls_idx, extra_idx])
        idx_list.append(cls_idx)

    final_idx = np.concatenate(idx_list)
    rng.shuffle(final_idx)

    if hasattr(X, "iloc"):
        X_res = X.iloc[final_idx].reset_index(drop=True)
    else:
        X_res = X[final_idx]
    y_res = y[final_idx]
    return X_res, y_res


NUMERIC_FEATURES = [
    "age",
    "daily_social_media_hours",
    "sleep_hours",
    "screen_time_before_sleep",
    "academic_performance",
    "physical_activity",
    "stress_level",
    "anxiety_level",
    "addiction_level",
    "social_interaction_level",  # سيتحول لرقم قبل الوصول للـ scaler
    "social_daily",
    "screen_time_",
]
CATEGORICAL_FEATURES = ["gender", "platform_usage"]
TARGET = "depression_label"

def build_preprocessing_pipeline():
    """Pipeline المعالجة فقط (هندسة الميزات + Scaling/Encoding)، بدون الموديل.
    يُستخدم لتحويل بيانات التدريب قبل عمل الـ oversampling يدويًا."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("feature_engineering", FeatureEngineer()),
            ("preprocessor", preprocessor),
        ]
    )


def build_full_pipeline(fitted_preprocessing_pipeline, fitted_model):
    """يبني Pipeline نهائي جاهز للنشر (deployment) من خطوات مدرّبة مسبقًا.
    لا يعيد التدريب - فقط يجمع الخطوات المدرّبة بكائن واحد قابل للحفظ بـ pickle."""
    return Pipeline(
        steps=[
            ("feature_engineering", fitted_preprocessing_pipeline.named_steps["feature_engineering"]),
            ("preprocessor", fitted_preprocessing_pipeline.named_steps["preprocessor"]),
            ("model", fitted_model),
        ]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="Teen_Mental_Health_Dataset.csv",
        help="مسار ملف الداتا CSV",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1) نفّذ المعالجة (feature engineering + scaling/encoding) مرة واحدة على التدريب
    preprocessing_pipeline = build_preprocessing_pipeline()
    x_train_transformed = preprocessing_pipeline.fit_transform(x_train, y_train)

    # 2) موازنة الفئات يدويًا (oversampling) على البيانات بعد التحويل
    x_train_res, y_train_res = random_oversample(x_train_transformed, y_train.values)

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(random_state=42),
    }

    metrics = {}
    best_name, best_pipeline, best_acc = None, None, -1
    all_pipelines = {}

    for name, model in models.items():
        model.fit(x_train_res, y_train_res)

        # نجمع خطوات المعالجة (مدرّبة) + الموديل (مدرّب) بـ Pipeline واحد جاهز للنشر
        full_pipeline = build_full_pipeline(preprocessing_pipeline, model)
        all_pipelines[name] = full_pipeline

        preds = full_pipeline.predict(x_test)
        acc = accuracy_score(y_test, preds)
        metrics[name] = {
            "accuracy": acc,
            "report": classification_report(y_test, preds, output_dict=True),
        }
        print(f"{name}: accuracy = {acc:.4f}")

        if acc > best_acc:
            best_name, best_pipeline, best_acc = name, full_pipeline, acc

    print(f"\nأفضل موديل: {best_name} (accuracy = {best_acc:.4f})")

    # نحفظ أفضل Pipeline كامل (معالجة + موديل) بملف pickle واحد
    with open("model_pipeline.pkl", "wb") as f:
        pickle.dump(best_pipeline, f)

    # نحفظ أيضاً كل الـ pipelines (اختياري - للمقارنة لاحقاً)
    with open("all_pipelines.pkl", "wb") as f:
        pickle.dump(all_pipelines, f)

    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str, ensure_ascii=False)

    with open("feature_columns.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "numeric": NUMERIC_FEATURES,
                "categorical": CATEGORICAL_FEATURES,
                "raw_input_columns": [
                    "age",
                    "gender",
                    "daily_social_media_hours",
                    "platform_usage",
                    "sleep_hours",
                    "screen_time_before_sleep",
                    "academic_performance",
                    "physical_activity",
                    "social_interaction_level",
                    "stress_level",
                    "anxiety_level",
                    "addiction_level",
                ],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\nتم الحفظ:")
    print(" - model_pipeline.pkl   (أفضل موديل + كل خطوات المعالجة)")
    print(" - all_pipelines.pkl    (جميع الموديلات المدربة)")
    print(" - metrics.json         (تقارير الدقة)")
    print(" - feature_columns.json (أسماء الأعمدة المطلوبة كمدخل)")


if __name__ == "__main__":
    main()
