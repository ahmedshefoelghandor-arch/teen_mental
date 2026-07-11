# نشر (Deployment) موديل التنبؤ بالاكتئاب لدى المراهقين

## المشكلة في النوتبوك الأصلي
النوتبوك الأصلي (`health.ipynb`) درّب الموديل وحفظه بـ `joblib`، لكنه **لم يحفظ**
الـ `OneHotEncoder` ولا الـ `StandardScaler` المستخدمين في معالجة البيانات.
هذا يعني أن أي بيانات جديدة (مثل بيانات مستخدم في تطبيق Streamlit) ما راح تقدر
تتحول لنفس الشكل اللي تدرب عليه الموديل → تنبؤات غلط أو أخطاء.

## الحل هنا
تم بناء `sklearn Pipeline` واحد متكامل يشمل:
1. **هندسة الميزات (Feature Engineering)** (في `feature_engineering.py`):
   تحويل `social_interaction_level` من نص إلى رقم، وإنشاء `social_daily`
   و `screen_time_`.
2. **المعالجة (Preprocessing)**: `StandardScaler` للأعمدة الرقمية، و
   `OneHotEncoder` للأعمدة النصية (`gender`, `platform_usage`).
3. **موازنة الفئات**: Random Oversampling يدوي (بدون الحاجة لمكتبة
   `imbalanced-learn` الخارجية) لمعالجة عدم توازن `depression_label`
   (1169 عينة "0" مقابل 31 عينة "1" فقط).
4. **الموديل**: تم تدريب `LogisticRegression` و `RandomForestClassifier`
   واختيار الأفضل تلقائيًا حسب الدقة.

كل هذا يُحفظ بملف **pickle واحد** (`model_pipeline.pkl`) بحيث عند التحميل،
تقدر تمرر بيانات خام (raw) مباشرة والـ Pipeline يسوي كل المعالجة تلقائيًا.

> ملاحظة تقنية: كلاس `FeatureEngineer` موضوع بملف مستقل
> (`feature_engineering.py`) وليس داخل `train_model.py` لأن pickle يربط
> الكلاسات المخصصة بالموديول اللي عُرّفت فيه، ولو كان معرّف داخل سكربت
> التشغيل الرئيسي بيرتبط بـ `__main__` ويفشل فك الترميز في أي سكربت ثاني.

## ✅ النتائج الفعلية (تم تدريب الموديل على بياناتك الحقيقية)

| الموديل | Accuracy | Precision (فئة 1) | Recall (فئة 1) | F1 (فئة 1) |
|---|---|---|---|---|
| Logistic Regression | 97.08% | 0.462 | 1.000 | 0.632 |
| **Random Forest (الأفضل ✅)** | **99.58%** | **1.000** | **0.833** | **0.909** |

تم اختيار **Random Forest** تلقائيًا وحفظه في `model_pipeline.pkl`.

تم اختبار الملف فعليًا بتحميله من سكربت منفصل وتمرير بيانات جديدة خام، والنتائج
منطقية (بروفايل عالي التوتر/قلة نوم → تنبؤ باكتئاب، بروفايل صحي → تنبؤ سلبي).

## خطوات التشغيل

### 1. التدريب (تم تنفيذه بالفعل هنا، لكن لو حبيت تعيد التدريب)
```bash
pip install -r requirements.txt
python train_model.py --csv Teen_Mental_Health_Dataset.csv
```
هذا ينتج:
- `model_pipeline.pkl` → أفضل موديل + كل خطوات المعالجة (هذا اللي يستخدمه Streamlit)
- `all_pipelines.pkl` → كل الموديلات المدربة (للمقارنة)
- `metrics.json` → تقارير الدقة لكل موديل
- `feature_columns.json` → أسماء الأعمدة المطلوبة كمدخل

### 2. تشغيل تطبيق Streamlit
```bash
streamlit run app.py
```
تأكد أن `model_pipeline.pkl` و `feature_engineering.py` موجودين في نفس مجلد
`app.py`.

## الملفات
- `train_model.py` — سكربت التدريب
- `feature_engineering.py` — كلاس هندسة الميزات (مطلوب لفك ترميز الـ pickle)
- `app.py` — تطبيق Streamlit للنشر
- `model_pipeline.pkl` — **الموديل النهائي الجاهز** (Random Forest + كل المعالجة)
- `all_pipelines.pkl` — كل الموديلات المدربة (للمقارنة/التجربة)
- `metrics.json` — تقارير الدقة التفصيلية
- `feature_columns.json` — مرجع لأسماء الأعمدة المطلوبة كمدخل
- `requirements.txt` — المتطلبات (streamlit, pandas, numpy, scikit-learn)
