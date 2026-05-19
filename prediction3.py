# 导入包
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
import shap
import matplotlib.pyplot as plt
# 导入必要的组件以显示SHAP的HTML可视化
import streamlit.components.v1 as components


## ===================== 加载模型 =====================##
model_diabetes = joblib.load("C:/Users/HZH/Desktop/糖尿病和MCI/模型部署/rf_model_1.pkl")   # 糖尿病模型
model_prediabetes = joblib.load("C:/Users/HZH/Desktop/糖尿病和MCI/模型部署/rf_model_2.pkl") # 糖尿病前期模型
# 简单查看两个模型的特征
print("糖尿病模型特征：", model_diabetes.feature_names_in_)
print("糖尿病前期模型特征：", model_prediabetes.feature_names_in_)

## ===================== 模型选择 =====================##
st.sidebar.title("👉🏻 Model Selection")
model_option = st.sidebar.selectbox(
    "",
    ["🟡Prediabetes","🔴Diabetes"],
    format_func=lambda x: x
)

# 根据选择决定使用哪个模型及其特征配置
if model_option == "🔴Diabetes":
    model = model_diabetes
    st.title("MCI Prediction Model for patients with diabetes")
    CATEGORICAL_FEATURES = ["Education", "IADL", "Depression"]
    FEATURE_NAMES = {
        "Education": "Education",
        "mDMT": "mDMT",
        "IADL": "IADL",
        "Depression": "Depression",
        "Handgrip_strength": "Handgrip strength(kg)",
        "Weight": "Weight(kg)"
    }

else:
    model = model_prediabetes
    st.title("MCI prediction model for patients with prediabetes")
    CATEGORICAL_FEATURES = ["Education", "Residence", "IADL", "Depression", "Loneliness"]
    FEATURE_NAMES = {
        "Education": "Education",
        "Residence": "Residence",
        "mDMT": "mDMT",
        "IADL": "IADL",
        "Depression": "Depression",
        "Loneliness": "Loneliness",
        "Weight": "Weight(kg)"
    }

# 查看特征 - 这会显示模型期望的特征顺序
model_feature_names = model.feature_names_in_
print("模型训练时的特征名：", model_feature_names)
print("模型训练时的特征数量：", len(model_feature_names))

## ===================== 特征列表与配置 =====================##
# 修正特征顺序，使其与模型训练时的顺序一致
FEATURES = model_feature_names  # 使用模型的特征顺序

NUMERICAL_FEATURES = [f for f in FEATURES if f not in CATEGORICAL_FEATURES]

## ===================== Streamlit 页面配置 =====================##
# 设置Streamlit页面配置：页面标题和宽屏布局
st.set_page_config(page_title="Prediction Model", layout="wide")

## ===================== 单样本预测 =============================##
# 创建空字典用于存储用户输入的所有特征值
input_data = {} 
col1, col2 = st.columns(2)

# 遍历特征生成输入组件
for i, feature in enumerate(FEATURES):
    # 按奇偶分配到不同列
    with col1 if i % 2 == 0 else col2:
        feature_name = FEATURE_NAMES.get(feature, feature)
        if feature in CATEGORICAL_FEATURES:
            # 多分类特征：Education
            if feature == "Education":
                val = st.selectbox(
                    f"{feature_name}",
                    options=[1,2,3],
                    format_func=lambda x: {
                        1: "Illiterate",
                        2: "Less than Middle school",
                        3: "Middle school and above"
                    }[x],
                    key=feature
                )
            # 二分类特征：Residence
            elif feature == "Residence":
                val = st.selectbox(
                    f"{feature_name}",
                    options=[0,1],
                    format_func=lambda x: "Rural" if x==0 else "Urban",
                    key=feature
                )
            # IADL / Depression / Loneliness 用 Yes/No
            else:
                val = st.selectbox(
                    f"{feature_name}",
                    options=[0,1],
                    format_func=lambda x: "Yes" if x==1 else "No",
                    key=feature
                )
        else:
            # 数值特征使用数字输入，并设置合理范围
            if feature == "mDMT":
                val = st.number_input(f"{feature_name}", min_value=0.0, max_value=25.0, value=10.0, step=0.1)
            elif feature == "Handgrip_strength":
                val = st.number_input(f"{feature_name}", min_value=10.0, max_value=60.0, value=30.0, step=0.1) 
            elif feature == "Weight":
                val = st.number_input(f"{feature_name}", min_value=30.0, max_value=100.00, value=50.0, step=0.1)
            else:
                val = st.number_input(f"{feature_name}", value=0.0, step=0.1)
        # 将用户输入的特征值存储到input_data字典中，键为特征名，值为用户输入值
        input_data[feature] = val

# 预测按钮与逻辑
if st.button("🔮 Predict"):
    try:
        # 构造输入DataFrame，确保列顺序与模型期望一致
        df_input = pd.DataFrame([input_data], columns=FEATURES)
        
        # 处理可能的分类特征（如果有字符串类型）
        for col in df_input.columns:
            if df_input[col].dtype == object:
                le = LabelEncoder()
                df_input[col] = le.fit_transform(df_input[col].astype(str))
        
        # 标准化数值特征（注意：实际部署应使用训练时的scaler，此处为简化处理）
        #scaler = StandardScaler()
        #X_scaled = scaler.fit_transform(df_input)
        X_scaled = df_input
        
        # 模型预测
        # model.predict返回预测类别数组，[0]表示取第一个样本的预测结果
        y_pred = model.predict(X_scaled)[0]
        # model.predict_proba返回概率预测数组，[0][1]表示第一个样本预测为类别1的概率
        y_proba = model.predict_proba(X_scaled)[0][1]
        
        # 显示结果
        st.success(f"MCI Probability: {(y_proba * 100):.1f}%")
        
     ## ===================== SHAP分析 =====================##
        # 初始化SHAP解释器
        explainer = shap.TreeExplainer(model)
        # 计算SHAP值
        shap_values = explainer.shap_values(X_scaled)
        # 解释第n+1个样本（索引从0开始）。注意：只能为0
        sample_index = 0   
        # 设定要显示的特征数量 
        top_n = 10 
        ####  SHAP Force Plot ####
        st.subheader("📊 Force Plot")         
        # 创建force_plot
        force_plot_html = shap.force_plot(
            explainer.expected_value[1],        
            shap_values[sample_index, :top_n, 1],  
            features=df_input.iloc[sample_index, :top_n],   
            feature_names=df_input.columns,  
            matplotlib=False,                 
            contribution_threshold=0 )
        # 将SHAP的force_plot转换为HTML并在Streamlit中显示
        shap_html = f"<head>{shap.getjs()}</head><body>{force_plot_html.html()}</body>"
        components.html(shap_html, height=280,width='100%') # 调整高度以适应列布局
       
    except Exception as e:
        st.error(f"Prediction process error:{str(e)}")

## 打开终端win+R,再运行streamlit run "合并后的文件路径.py"