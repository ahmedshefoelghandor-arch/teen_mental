

import pickle

import numpy as np
import pandas as pd
import streamlit as st

#
from feature_engineering import FeatureEngineer  # noqa: F401


st.set_page_config(page_title="Teen Mental Health Predictor", page_icon="🧠", layout="centered")


@st.cache_resource
def load_pipeline(path: str = "model_pipeline.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    st.title("🧠 التنبؤ بخطر الاكتئاب لدى المراهقين")
    st.write(
        "هذا التطبيق يستخدم موديل Machine Learning (مدرّب مسبقًا) للتنبؤ باحتمال "
        "وجود مؤشرات اكتئاب بناءً على عادات استخدام السوشيال ميديا ونمط الحياة."
    )

    try:
        pipeline = load_pipeline()
    except FileNotFoundError:
        st.error(
            "لم يتم العثور على ملف model_pipeline.pkl.\n\n"
            "شغّل أولاً: `python train_model.py --csv Teen_Mental_Health_Dataset.csv` "
            "لإنشاء الملف، ثم ضعه في نفس مجلد app.py."
        )
        st.stop()

    st.header("📋 أدخل بيانات المستخدم")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("العمر", 13, 19, 16)
        gender = st.selectbox("الجنس", ["male", "female"])
        daily_social_media_hours = st.slider(
            "ساعات استخدام السوشيال ميديا يوميًا", 0.0, 12.0, 4.5, 0.1
        )
        platform_usage = st.selectbox(
            "المنصة الأكثر استخدامًا", ["Instagram", "TikTok", "Both"]
        )
        sleep_hours = st.slider("عدد ساعات النوم", 0.0, 12.0, 7.0, 0.1)
        screen_time_before_sleep = st.slider(
            "استخدام الشاشة قبل النوم (ساعات)", 0.0, 5.0, 1.5, 0.1
        )

    with col2:
        academic_performance = st.slider("المعدل الدراسي (GPA)", 0.0, 4.0, 3.0, 0.01)
        physical_activity = st.slider("النشاط البدني (ساعات يوميًا)", 0.0, 5.0, 1.0, 0.1)
        social_interaction_level = st.selectbox(
            "مستوى التفاعل الاجتماعي", ["low", "medium", "high"]
        )
        stress_level = st.slider("مستوى التوتر (1-10)", 1, 10, 5)
        anxiety_level = st.slider("مستوى القلق (1-10)", 1, 10, 5)
        addiction_level = st.slider("مستوى الإدمان الرقمي (1-10)", 1, 10, 5)

    input_df = pd.DataFrame(
        [
            {
                "age": age,
                "gender": gender,
                "daily_social_media_hours": daily_social_media_hours,
                "platform_usage": platform_usage,
                "sleep_hours": sleep_hours,
                "screen_time_before_sleep": screen_time_before_sleep,
                "academic_performance": academic_performance,
                "physical_activity": physical_activity,
                "social_interaction_level": social_interaction_level,
                "stress_level": stress_level,
                "anxiety_level": anxiety_level,
                "addiction_level": addiction_level,
            }
        ]
    )

    st.divider()

    if st.button("🔍 تنبأ الآن", type="primary", use_container_width=True):
        prediction = pipeline.predict(input_df)[0]

        proba = None
        if hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba(input_df)[0]

        if prediction == 1:
            st.error("⚠️ النموذج يشير إلى وجود مؤشرات اكتئاب محتملة.")
        else:
            st.success("✅ النموذج لا يشير إلى وجود مؤشرات اكتئاب واضحة.")

        if proba is not None:
            st.write(f"احتمالية عدم وجود اكتئاب: **{proba[0]*100:.1f}%**")
            st.write(f"احتمالية وجود اكتئاب: **{proba[1]*100:.1f}%**")
            st.progress(float(proba[1]))

        st.caption(
            "⚠️ هذا التطبيق للأغراض التعليمية فقط وليس بديلاً عن التشخيص "
            "الطبي أو النفسي المتخصص."
        )

    with st.expander("📊 عرض البيانات المدخلة (Debug)"):
        st.dataframe(input_df)


if __name__ == "__main__":
    main()
