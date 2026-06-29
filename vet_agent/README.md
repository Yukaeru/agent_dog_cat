# 🐾 Vet AI Assistant: A Human-in-the-Loop Clinical Decision Support System

## Overview
The **Vet AI Assistant** is a multi-agent system built using `LangGraph`, `Streamlit`, and Google's `Gemini 1.5 Pro`. It is designed to act as a "second opinion" for veterinarians by autonomously screening patient blood test results (Biochemistry and CBC), inferring potential diseases using LLMs, and cross-checking these inferences with statistical Bayesian models and standard veterinary guidelines.

This project was built for the **Kaggle AI Agents: Intensive Vibe Coding Capstone Project (Agents for Good Track)**.

## Key Features
- **Data Screening:** Checks values against comprehensive species-specific reference ranges.
- **Agentic Workflow:** Uses `LangGraph` conditional edges to route anomalous metrics to the reasoning LLM.
- **Human-in-the-Loop (HITL):** Graph execution is intentionally paused (`interrupt`) before report generation. A veterinarian must review and approve the AI's findings via the Streamlit UI, ensuring patient safety.
- **Explainability Tools:** Mocks an MCP implementation to pull clinical guidelines and uses a Bayesian probability tool for cross-referencing.
- **Multi-language Support:** UI is available in English and Japanese.

## Setup & Local Execution
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set your Google API Key:
   ```bash
   export GOOGLE_API_KEY="your_api_key_here"
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## 🛠 Troubleshooting & Learnings During Development
During the building and deployment of this agent to Google Cloud Run, we encountered several valuable learning moments:

### 1. Cloud Run Deployment & Authentication
- **Issue:** Attempting to run `gcloud auth login` via an automated headless background script failed because `gcloud` explicitly requires a TTY (keyboard input) for the OAuth verification code.
- **Solution:** Always run authentication manually in a standard terminal.

### 2. Google Cloud Billing Requirement
- **Issue:** `gcloud run deploy` failed with `FAILED_PRECONDITION: Billing account not found`.
- **Learning:** Even for services covered under the "Always Free" tier (like Cloud Run's generous 2 million requests/month), Google Cloud requires a valid billing account linked to the project to prevent spam. 

### 3. Missing Environment Variables on Cloud Run
- **Issue:** The app deployed successfully but fell back to its "PoC/Mock Mode" instead of calling Gemini.
- **Solution:** The `GOOGLE_API_KEY` was active locally but not passed to the Cloud Run container. Fixed dynamically without rebuilding the image by running:
  ```bash
  gcloud run services update vet-assistant-app --update-env-vars GOOGLE_API_KEY="your_api_key"
  ```

### 4. Dependency Management for Production
- **Issue:** The LLM failed to trigger with `ModuleNotFoundError: No module named 'langchain_google_genai'`.
- **Learning:** Local environments often have libraries installed globally or from previous projects. We had to strictly add `langchain-google-genai` to `requirements.txt` to ensure the Docker container built correctly.

### 5. Gemini API Model String Updates
- **Issue:** `404 NOT_FOUND` for `models/gemini-1.5-pro` when calling the API.
- **Learning:** Google API endpoints are frequently updated. The exact string `gemini-1.5-pro` was deprecated/unavailable in the specific API version used by the LangChain package. Updating the model initialization to `gemini-1.5-pro-latest` immediately resolved the issue.
