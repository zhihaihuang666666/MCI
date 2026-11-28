# 导入包
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.ensemble import RandomForestClassifier


## ===================== 加载模型 =====================##
#model_diabetes = joblib.load("C:/Users/HZH/Desktop/糖尿病和MCI二修/模型部署/rf_model_2.pkl")    # 糖尿病模型
#model_prediabetes = joblib.load("C:/Users/HZH/Desktop/糖尿病和MCI二修/模型部署/rf_model_1.pkl") # 糖尿病前期模型
model_diabetes = joblib.load("rf_model_2.pkl")    # 糖尿病模型
model_prediabetes = joblib.load("rf_model_1.pkl") # 糖尿病前期模型
#streamlit run "C:/Users/HZH/Desktop/糖尿病和MCI二修/模型部署/prediction.py"

# 简单查看两个模型的特征
print("糖尿病模型特征：", model_diabetes.feature_names_in_)
print("糖尿病前期模型特征：", model_prediabetes.feature_names_in_)


## ===================== 开头设置 =====================##
# 沿用上传代码中的模型对应关系
MODEL_CONFIG = {
    "Prediabetes": {
        "filename": "rf_model_1.pkl",
        "features": [
            "Education", "Residence", "mDMT", "IADL", "Depression",
            "Loneliness", "Handgrip_strength", "Weight"
        ],
    },
    "Diabetes": {
        "filename": "rf_model_2.pkl",
        "features": [
            "Education", "mDMT", "IADL", "Depression",
            "Handgrip_strength", "Height", "Weight"
        ],
    },
}

EDUCATION_LABELS = {
    1: "Illiterate",
    2: "Less than Middle school",
    3: "Middle school and above",
}
RESIDENCE_LABELS = {0: "Rural", 1: "Urban"}
YES_NO_LABELS = {0: "No", 1: "Yes"}
CATEGORICAL_FEATURES = {"Education", "Residence", "IADL", "Depression", "Loneliness"}
FEATURE_NAMES = {
    "Education": "Education",
    "Residence": "Residence",
    "mDMT": "Annual mean daily mean temperature (°C)",
    "IADL": "IADL impairment",
    "Depression": "Depression",
    "Loneliness": "Loneliness",
    "Handgrip_strength": "Handgrip strength (kg)",
    "Height": "Height (m)",
    "Weight": "Weight (kg)",
}
SHAP_FEATURE_NAMES = {
    **FEATURE_NAMES,
    "mDMT": "mDMT (°C)",
}
NUMERICAL_INPUTS = {
    # min、max为输入校验范围，不代表模型已在整个范围内得到验证
    "mDMT": {"min_value": -30.0, "max_value": 50.0, "value": 15.0, "step": 0.1, "format": "%.1f"},
    "Handgrip_strength": {"min_value": 0.0, "max_value": 120.0, "value": 30.0, "step": 0.1, "format": "%.1f"},
    "Height": {"min_value": 0.8, "max_value": 2.5, "value": 1.60, "step": 0.01, "format": "%.2f"},
    "Weight": {"min_value": 10.0, "max_value": 250.0, "value": 60.0, "step": 0.1, "format": "%.1f"},
}
FEATURE_HELP = {
    "mDMT": (
        "Annual mean daily mean temperature for the participant's residential area "
        "and assessment year (°C), using the data source and matching method used in the study."
    ),
    "IADL": (
        "Yes: difficulty in at least one of managing money, taking medication, shopping, "
        "preparing meals, housework, or using a telephone."
    ),
    "Handgrip_strength": "Dominant-hand grip strength in kilograms.",
    "Height": "Measured height in meters; for example, enter 1.60 for 160 cm.",
    "Weight": "Measured body weight in kilograms.",
}


## ===================== 核对模型 =====================##
def check_model(model, expected_features):
    """使用模型保存的真实特征顺序，避免模型对应关系或输入列发生错位。"""
    if not hasattr(model, "feature_names_in_"):
        raise ValueError("The model does not contain its original feature names.")
    features = list(model.feature_names_in_)
    if len(features) != len(expected_features) or set(features) != set(expected_features):
        raise ValueError(
            f"The selected model has unexpected features: {features}. "
            "Please check the model filenames."
        )
    classes = np.asarray(model.classes_)
    if set(classes.tolist()) != {0, 1}:
        raise ValueError("The model must use class 0 for non-MCI and class 1 for MCI.")
    # 这两份上传文件都是仅包含一个RandomForestClassifier步骤的流水线
    if hasattr(model, "steps"):
        if len(model.steps) != 1:
            raise ValueError("This deployment expects the original one-step RF pipeline.")
        estimator = model.steps[-1][1]
    else:
        estimator = model
    if not isinstance(estimator, RandomForestClassifier):
        raise ValueError("The selected model is not a random forest classifier.")
    return features, int(np.flatnonzero(classes == 1)[0]), estimator


def make_input_frame(input_data, features):
    """保持训练时的特征名、顺序和类别编码，不重新编码、插补或标准化。"""
    frame = pd.DataFrame([input_data], columns=features)
    frame = frame.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Please provide a finite value for every feature.")
    return frame


## ===================== SHAP解释 =====================##
def get_shap_values(estimator, frame, class_index, expected_probability):
    # 解释流水线中的RF，而不是把整个imblearn流水线传给TreeExplainer
    explainer = shap.TreeExplainer(estimator, feature_perturbation="tree_path_dependent")
    raw_values = explainer.shap_values(frame)
    if isinstance(raw_values, list):
        values = np.asarray(raw_values[class_index])[0]
    else:
        raw_values = np.asarray(raw_values)
        if raw_values.ndim != 3:
            raise ValueError(f"Unexpected SHAP array shape: {raw_values.shape}.")
        values = raw_values[0, :, class_index]
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[class_index])
    if values.shape != (frame.shape[1],):
        raise ValueError("The SHAP feature count does not match the input.")
    if not np.isclose(base_value + values.sum(), expected_probability, atol=1e-6, rtol=1e-6):
        raise ValueError("The SHAP explanation does not match the model's MCI probability.")
    return base_value, values


def get_display_values(frame):
    """仅格式化SHAP图中的显示值；预测始终使用原始数值。"""
    display_values = []
    for feature in frame.columns:
        value = frame.iloc[0][feature]
        if feature == "Education":
            display_values.append(EDUCATION_LABELS[int(value)])
        elif feature == "Residence":
            display_values.append(RESIDENCE_LABELS[int(value)])
        elif feature in CATEGORICAL_FEATURES:
            display_values.append(YES_NO_LABELS[int(value)])
        else:
            display_values.append(f"{value:.2f}" if feature == "Height" else f"{value:.1f}")
    return np.asarray(display_values, dtype=object)


def show_shap_explanation(estimator, frame, class_index, probability):
    base_value, values = get_shap_values(estimator, frame, class_index, probability)
    display_names = [SHAP_FEATURE_NAMES[feature] for feature in frame.columns]
    display_values = get_display_values(frame)

    st.subheader("📊 Force Plot")
    st.caption("Red increases and blue decreases the model's MCI probability relative to its baseline.")
    force_plot = shap.force_plot(
        base_value,
        values,
        features=display_values,
        feature_names=display_names,
        out_names="MCI probability",
        matplotlib=False,
        contribution_threshold=0,
    )
    force_html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        + shap.getjs()
        + "</head><body style='margin:0'>"
        + force_plot.html()
        + "</body></html>"
    )
    # 新版Streamlit使用st.iframe；旧版通过components.html显示相同的SHAP图
    if callable(getattr(st, "iframe", None)):
        st.iframe(force_html, height=300, alt="Individual SHAP force plot for MCI probability")
    else:
        import streamlit.components.v1 as components
        components.html(force_html, height=300, scrolling=True)

## ===================== 页面及单样本预测 =====================##
def main():
    st.set_page_config(page_title="MCI Identification Tool", layout="wide")
    st.sidebar.title("👉 Model Selection")
    population_labels = {"Prediabetes": "🟡 Prediabetes", "Diabetes": "🔴 Diabetes"}
    model_option = st.sidebar.selectbox(
        "Population",
        ["Prediabetes", "Diabetes"],
        format_func=population_labels.get,
        label_visibility="collapsed",
    )
    config = MODEL_CONFIG[model_option]
    st.title(f"MCI identification in individuals with {model_option.lower()}")

    try:
        model = model_diabetes if model_option == "Diabetes" else model_prediabetes
        features, class_index, estimator = check_model(model, config["features"])
    except Exception as error:
        st.error(f"Model loading failed: {error}")
        st.info("Place the supplied model files beside prediction.py and install the supplied requirements.txt.")
        st.stop()

    input_data = {}
    with st.form("prediction_form"):
        columns = st.columns(2)
        for index, feature in enumerate(features):
            with columns[index % 2]:
                label = FEATURE_NAMES[feature]
                key = f"{model_option}_{feature}"
                help_text = FEATURE_HELP.get(feature)
                if feature in CATEGORICAL_FEATURES:
                    if feature == "Education":
                        labels = EDUCATION_LABELS
                    elif feature == "Residence":
                        labels = RESIDENCE_LABELS
                    else:
                        labels = YES_NO_LABELS
                    input_data[feature] = st.selectbox(
                        label,
                        options=list(labels),
                        format_func=lambda value, labels=labels: labels[value],
                        key=key,
                        help=help_text,
                    )
                else:
                    input_data[feature] = st.number_input(
                        label, key=key, help=help_text, **NUMERICAL_INPUTS[feature]
                    )
        submitted = st.form_submit_button("Calculate MCI probability", type="primary")

    if submitted:
        try:
            frame = make_input_frame(input_data, features)
            # 仅使用保存的模型预测；不重新训练、不进行SMOTE、不拟合单个样本的编码器
            probabilities = np.asarray(model.predict_proba(frame), dtype=float)[0]
            probability = float(probabilities[class_index])
            if not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1.0):
                raise ValueError("The model returned invalid probabilities.")
            st.metric("MCI probability", f"{probability:.1%}")
            # 两份pkl未保存研究使用的分类阈值，因此只报告概率，不擅自使用0.5判定类别
        except Exception as error:
            st.error(f"Prediction failed: {error}")
            return
        try:
            show_shap_explanation(estimator, frame, class_index, probability)
        except Exception as error:
            st.error(f"SHAP explanation failed: {error}")


if __name__ == "__main__":
    main()
