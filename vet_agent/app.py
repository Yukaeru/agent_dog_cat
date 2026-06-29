import streamlit as st
import pandas as pd
import uuid
import os
from agent.graph import create_workflow

# Initialize session state for LangGraph Memory checkpointer
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    
if "graph_app" not in st.session_state:
    st.session_state.graph_app = create_workflow()
    
if "workflow_state" not in st.session_state:
    st.session_state.workflow_state = "upload" # upload -> running -> review -> finished

if "lang" not in st.session_state:
    st.session_state.lang = "ja"

st.set_page_config(page_title="Vet AI Assistant", page_icon="🐾", layout="wide")

# i18n Dictionary
I18N = {
    "en": {
        "title": "🐾 Veterinary Clinical Support AI",
        "desc": "This assistant screens blood test results, infers potential diseases, cross-checks with statistical models, and validates against treatment guidelines.",
        "step1": "1. Patient Selection / Data Entry",
        "input_mode": "Data Source",
        "mode_dummy": "Select Dummy Patient",
        "mode_manual": "Manual Entry",
        "avail_patients": "Available Patients (Dummy Data):",
        "select_patient": "Select a Patient ID to analyze:",
        "start_analysis": "Start Analysis",
        "dummy_not_found": "Dummy data not found.",
        "step2": "2. AI Analysis in Progress...",
        "processing": "Agent is processing the case...",
        "finished_node": "✅ Finished node: **{}**",
        "paused_review": "Analysis paused for Veterinarian Review (Human-in-the-loop).",
        "step3": "3. Veterinarian Review Required",
        "metrics_title": "### Patient Metrics (Masked PII)",
        "anomalies": "**Anomalies:**",
        "ai_title": "### AI Inference & Cross-Check",
        "primary_inf": "**Primary Inference:**",
        "guide_val": "**Guideline Validation:**",
        "stat_prob": "**Statistical Probs:**",
        "approve_q": "### Do you approve generating the final report based on these findings?",
        "btn_approve": "👍 Approve & Generate Report",
        "btn_reject": "👎 Reject & Cancel",
        "cancel_msg": "Analysis Cancelled.",
        "step4": "Generating Final Report...",
        "step5": "4. Final Diagnosis Report",
        "report_na": "Report not available.",
        "report_label": "Report",
        "btn_new": "Start New Case"
    },
    "ja": {
        "title": "🐾 獣医療サポートAIアシスタント",
        "desc": "このアシスタントは血液検査の結果をスクリーニングし、潜在的な疾患を推論し、統計モデルと照合して、標準的な治療ガイドラインと検証します。",
        "step1": "1. 患者データの選択 / 入力",
        "input_mode": "データソース",
        "mode_dummy": "ダミー患者から選択",
        "mode_manual": "手動入力",
        "avail_patients": "利用可能な患者データ（ダミー）:",
        "select_patient": "分析する患者IDを選択してください:",
        "start_analysis": "分析を開始",
        "dummy_not_found": "ダミーデータが見つかりません。",
        "step2": "2. AIによる分析を実行中...",
        "processing": "エージェントがケースを処理しています...",
        "finished_node": "✅ ノード完了: **{}**",
        "paused_review": "獣医師のレビューのため分析を一時停止しました（Human-in-the-loop）。",
        "step3": "3. 獣医師による承認が必要です",
        "metrics_title": "### 患者の検査値（個人情報マスク済み）",
        "anomalies": "**異常値:**",
        "ai_title": "### AI推論とクロスチェック",
        "primary_inf": "**一次推論:**",
        "guide_val": "**ガイドライン検証:**",
        "stat_prob": "**統計的確率:**",
        "approve_q": "### これらの所見に基づいて最終レポートを生成してよろしいですか？",
        "btn_approve": "👍 承認してレポートを生成",
        "btn_reject": "👎 却下してキャンセル",
        "cancel_msg": "分析をキャンセルしました。",
        "step4": "最終レポートを生成中...",
        "step5": "4. 最終診断レポート",
        "report_na": "レポートは利用できません。",
        "report_label": "レポート",
        "btn_new": "新しいケースを開始"
    }
}

lang = st.sidebar.radio("Language / 言語", ["ja", "en"], index=0 if st.session_state.lang == "ja" else 1)
st.session_state.lang = lang
t = I18N[lang]

st.title(t["title"])
st.markdown(t["desc"])

# Metric configurations
ALL_METRICS = ["ALT", "AST", "ALP", "GGT", "TBIL", "BUN", "CREA", "PHOS", "CA", "TP", "ALB", "GLU", "LIP", "WBC", "RBC", "HCT", "PLT"]

# Step 1: Upload or Select Patient
if st.session_state.workflow_state == "upload":
    st.subheader(t["step1"])
    
    input_mode = st.radio(t["input_mode"], [t["mode_dummy"], t["mode_manual"]])
    
    if input_mode == t["mode_dummy"]:
        data_path = os.path.join(os.path.dirname(__file__), "data", "dummy_patients.csv")
        if os.path.exists(data_path):
            df = pd.read_csv(data_path)
            st.write(t["avail_patients"])
            st.dataframe(df)
            
            patient_id = st.selectbox(t["select_patient"], df["PatientID"].tolist())
            
            if st.button(t["start_analysis"]):
                st.session_state.patient_id = patient_id
                st.session_state.data_path = data_path
                st.session_state.workflow_state = "running"
                st.rerun()
        else:
            st.error(t["dummy_not_found"])
            
    elif input_mode == t["mode_manual"]:
        with st.form("manual_entry_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                age = st.number_input("Age (Years)", min_value=0, max_value=30, value=10)
            with col2:
                species = st.selectbox("Species", ["Dog", "Cat"])
            with col3:
                breed = st.text_input("Breed", value="Mixed")
                
            st.write("### Blood Test Metrics")
            metric_cols = st.columns(4)
            metric_inputs = {}
            for i, metric in enumerate(ALL_METRICS):
                with metric_cols[i % 4]:
                    val = st.number_input(f"{metric} (Optional)", min_value=0.0, value=0.0, step=1.0)
                    if val > 0:
                        metric_inputs[metric] = val
                        
            submit = st.form_submit_button(t["start_analysis"])
            if submit:
                # Create a temporary CSV
                tmp_id = f"M-{str(uuid.uuid4())[:8]}"
                data = {"PatientID": [tmp_id], "Age": [age], "Species": [species], "Breed": [breed]}
                for k, v in metric_inputs.items():
                    data[k] = [v]
                    
                df = pd.DataFrame(data)
                tmp_csv_path = os.path.join(os.path.dirname(__file__), "data", f"tmp_{tmp_id}.csv")
                os.makedirs(os.path.dirname(tmp_csv_path), exist_ok=True)
                df.to_csv(tmp_csv_path, index=False)
                
                st.session_state.patient_id = tmp_id
                st.session_state.data_path = tmp_csv_path
                st.session_state.workflow_state = "running"
                st.rerun()

# Step 2: Run Agent
if st.session_state.workflow_state == "running":
    st.subheader(t["step2"])
    
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    initial_state = {
        "csv_file_path": st.session_state.data_path,
        "patient_id": st.session_state.patient_id,
    }
    
    with st.spinner(t["processing"]):
        for event in st.session_state.graph_app.stream(initial_state, config=config):
            for node_name, state_update in event.items():
                st.write(t["finished_node"].format(node_name))
                
        state = st.session_state.graph_app.get_state(config)
        if state.next and "generate_report" in state.next:
            st.success(t["paused_review"])
            st.session_state.workflow_state = "review"
            st.rerun()
        else:
            st.session_state.workflow_state = "finished"
            st.rerun()

# Step 3: Review and Approve
if st.session_state.workflow_state == "review":
    st.subheader(t["step3"])
    
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    state = st.session_state.graph_app.get_state(config)
    agent_state = state.values
    
    col1, col2 = st.columns(2)
    with col1:
        st.write(t["metrics_title"])
        st.json(agent_state.get("patient_meta", {}))
        st.json(agent_state.get("extracted_metrics", {}))
        st.error(f"{t['anomalies']} {agent_state.get('anomalies', {})}")
        
    with col2:
        st.write(t["ai_title"])
        st.info(f"{t['primary_inf']}\n{agent_state.get('primary_insights', '')}")
        st.warning(f"{t['guide_val']}\n{agent_state.get('guideline_validation', '')}")
        st.success(f"{t['stat_prob']}\n{agent_state.get('statistical_probs', {})}")

    st.write("---")
    st.markdown(t["approve_q"])
    
    col_app1, col_app2 = st.columns(2)
    with col_app1:
        if st.button(t["btn_approve"], type="primary"):
            st.session_state.workflow_state = "resume"
            st.rerun()
    with col_app2:
        if st.button(t["btn_reject"]):
            st.error(t["cancel_msg"])
            st.session_state.workflow_state = "upload"
            st.session_state.thread_id = str(uuid.uuid4())
            st.rerun()

# Step 4: Resume
if st.session_state.workflow_state == "resume":
    st.subheader(t["step4"])
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    
    for event in st.session_state.graph_app.stream(None, config=config):
        for node_name, state_update in event.items():
            st.write(t["finished_node"].format(node_name))
            
    st.session_state.workflow_state = "finished"
    st.rerun()

# Step 5: Finished
if st.session_state.workflow_state == "finished":
    st.subheader(t["step5"])
    
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    state = st.session_state.graph_app.get_state(config)
    final_report = state.values.get("final_report", t["report_na"])
    
    st.text_area(t["report_label"], final_report, height=400)
    
    if st.button(t["btn_new"]):
        st.session_state.workflow_state = "upload"
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()
