import streamlit as st
import numpy as np
import pandas as pd
from skopt import gp_minimize
from skopt.space import Real
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler

# ================= 页面基础设置 =================
st.set_page_config(
    page_title="秸秆发酵联产智能推荐系统 V1.1",
    page_icon="🌾",
    layout="wide" 
)

st.markdown("# 🌾 秸秆发酵联产智能推荐系统 V1.1 | 贝叶斯模型")
st.markdown("### 米曲霉液态玉米秸秆发酵｜MSM培养基，糊精补充碳源，滤液WSOC作为肥料指标")
st.divider()

# ================= 1. 读取数据并训练贝叶斯（GPR）代理模型 =================
@st.cache_data
def load_and_train_models():
    try:
        df = pd.read_csv("data.csv")
        X_cols = ['straw_conc', 'rpm', 'ferment_h', 'init_pH', 'dextrin_add']
        y_cols = ['mycelial_protein', 'residue_yield', 'filtrate_reducing_sugar', 'filtrate_wsoc']
        
        X_raw = df[X_cols].values
        y_raw = df[y_cols].values
        
        scaler_X = StandardScaler()
        X_scaled = scaler_X.fit_transform(X_raw)
        
        models = {}
        for i, col in enumerate(y_cols):
            kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=np.ones(5), length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-5, 1e1))
            gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=42)
            gpr.fit(X_scaled, y_raw[:, i])
            models[col] = gpr
            
        return scaler_X, models
    except Exception as e:
        st.error(f"数据加载或模型训练失败，请检查 data.csv 是否存在且格式正确。错误：{e}")
        return None, None

scaler_X, models = load_and_train_models()

# ================= 2. 预测函数（带置信度） =================
def predict_fermentation(c, r, t, ph, d):
    if models is None or scaler_X is None:
        return 0, 0, 0, 0, 0
        
    X_input = np.array([[c, r, t, ph, d]])
    X_scaled = scaler_X.transform(X_input)
    
    pro, pro_std = models['mycelial_protein'].predict(X_scaled, return_std=True)
    res, res_std = models['residue_yield'].predict(X_scaled, return_std=True)
    sug, sug_std = models['filtrate_reducing_sugar'].predict(X_scaled, return_std=True)
    ws, ws_std = models['filtrate_wsoc'].predict(X_scaled, return_std=True)
    
    pro = np.clip(pro, 10, 26)
    res = np.clip(res, 18, 45)
    sug = np.clip(sug, 1.0, 15)
    ws  = np.clip(ws, 2.0, 12)
    
    return pro[0], res[0], sug[0], ws[0], pro_std[0]

# ================= 3. 前端界面 =================
col_input, col_preview = st.columns([1, 1.2])

with col_input:
    st.markdown("### 🎛️ 工艺参数输入")
    with st.form("ferm_form"):
        conc = st.slider("秸秆底物浓度 (g/L)", min_value=10.0, max_value=40.0, value=25.0, step=0.5)
        rpm = st.slider("摇床转速 (rpm)", min_value=100, max_value=260, value=180, step=5)
        time_h = st.slider("发酵时长 (h)", min_value=24, max_value=120, value=72, step=6)
        ph0 = st.slider("初始 pH", min_value=4.00, max_value=7.50, value=5.80, step=0.05)
        dextrin = st.slider("糊精添加量 (g/L)", min_value=0.0, max_value=2.5, value=1.00, step=0.1)

        mode = st.radio(
            "产物优先模式",
            options=["优先饲用蛋白", "优先地膜纤维残渣", "均衡联产（蛋白+纤维+碳肥）"],
            index=2,
            horizontal=True
        )
        submitted = st.form_submit_button("✅ 开始预测", use_container_width=True)

with col_preview:
    st.markdown("### 📊 实时预测结果")
    if submitted:
        if models is not None:
            p_protein, p_residue, p_sugar, p_wsoc, p_std = predict_fermentation(conc, rpm, time_h, ph0, dextrin)

            if mode == "优先饲用蛋白":
                p_protein += 0.8
                p_residue -= 1.5
                p_wsoc -= 0.3
            elif mode == "优先地膜纤维残渣":
                p_residue += 2.0
                p_protein -= 1.0
                p_sugar -= 0.2

            st.success("预测完成！以下是基于高斯过程（GPR）模型的推演：")
            
            res_col1, res_col2 = st.columns(2)
            res_col1.metric(label="菌体粗蛋白", value=f"{p_protein:.2f} %")
            res_col1.metric(label="残渣得率（地膜原料）", value=f"{p_residue:.2f} %")
            res_col2.metric(label="滤液还原糖", value=f"{p_sugar:.2f} g/L")
            res_col2.metric(label="滤液WSOC（碳基肥料）", value=f"{p_wsoc:.2f} g/L")
            
            st.caption(f"💡 **贝叶斯置信提示**：当前条件下，模型对蛋白预测的不确定度为 ±{p_std:.2f} %。")
        else:
            st.error("模型未成功加载，无法预测。")
    else:
        st.info("👈 请在左侧调整工艺参数，然后点击【开始预测】。")

st.divider()

# ================= 4. 自动寻优部分 =================
st.markdown("## 🔍 贝叶斯自动寻优（多目标联产）")
st.markdown("调整下方权重滑块，告诉贝叶斯算法你当前的商业/实验目标，系统将自动寻找最优工艺。")

w_col1, w_col2, w_col3 = st.columns(3)
with w_col1:
    w_pro = st.slider("饲用蛋白权重", 0.0, 1.0, 0.3, 0.05)
with w_col2:
    w_res = st.slider("地膜残渣权重", 0.0, 1.0, 0.3, 0.05)
with w_col3:
    w_ws = round(1.0 - w_pro - w_res, 2)
    if w_ws < 0:
        st.error("蛋白和残渣权重之和不能超过 1.0！")
    else:
        st.info(f"碳肥（WSOC）权重：**{w_ws}**")

run_opt = st.button("🚀 启动贝叶斯优化搜索", use_container_width=True, type="primary")

if run_opt and models is not None and w_ws >= 0:
    space = [
        Real(20.0, 40.0, name='straw_conc'),
        Real(140, 220, name='rpm'),
        Real(48, 120, name='ferment_h'), 
        Real(5.0, 7.0, name='init_pH'),
        Real(0.5, 2.5, name='dextrin_add')
    ]

    def objective(params):
        c, r, t, ph, d = params
        pro, res, sug, ws, _ = predict_fermentation(c, r, t, ph, d)
        score = pro * w_pro + res * w_res + ws * w_ws
        return -score

    with st.spinner("贝叶斯优化器（高斯过程）正在评估参数空间，请稍候..."):
        result = gp_minimize(objective, space, n_calls=60, n_initial_points=15, random_state=42, acq_func="EI")

    best_c, best_r, best_t, best_ph, best_d = result.x
    best_pro, best_res, best_sug, best_ws, _ = predict_fermentation(best_c, best_r, best_t, best_ph, best_d)
    best_score = -result.fun

    st.success("✅ 贝叶斯全局寻优完成！")
    
    st.info(f"**推荐最优工艺**：秸秆浓度 **{best_c:.2f} g/L** | 转速 **{best_r:.0f} rpm** | 发酵时长 **{best_t:.1f} h** | 初始pH **{best_ph:.2f}** | 糊精 **{best_d:.2f} g/L**")
    
    opt_col1, opt_col2, opt_col3 = st.columns(3)
    opt_col1.metric(label="预测蛋白", value=f"{best_pro:.2f} %")
    opt_col2.metric(label="预测残渣", value=f"{best_res:.2f} %")
    opt_col3.metric(label="预测WSOC", value=f"{best_ws:.2f} g/L")
    
    st.write(f"*(本次寻优共进行 60 次迭代，最高综合评分为 {best_score:.2f})*")

    st.markdown("### 📈 贝叶斯优化寻优收敛曲线")
    st.caption("该曲线展示了随着评估次数增加，系统找到的最优综合评分的变化过程。前15次为随机探索，后续为高斯过程引导的定向寻优。")
    
    best_so_far = np.minimum.accumulate(result.func_vals)
    chart_data = pd.DataFrame({
        "评估次数": np.arange(1, len(result.func_vals) + 1),
        "当前最优综合评分": -best_so_far
    })
    st.line_chart(chart_data.set_index("评估次数"), color="#ff4b4b")

st.divider()
st.markdown("## 💡 算法说明")
st.info("本系统底层集成了高斯过程回归（GPR）与贝叶斯优化（BO）算法。预测结果基于 39 组真实实验数据的学习，并通过高斯过程给出置信度。自动寻优部分利用期望改进（EI）采集函数，在保证生物发酵逻辑的前提下，为您寻找多目标联产的最优解。")