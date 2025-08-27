# 📊 ChartWhisperer

ChartWhisperer analyzes chart images and answers questions using **open-source models**.

- Vision: **LLaVA-1.5-7B** (image → structured JSON)
- Reasoning: **Qwen2.5-1.5B-Instruct** (tool use + math)
- Agent: **LangChain ReAct** with two tools:
  - `chart_vision` → calls LLaVA
  - `python_calc` → safe math
- UI: **Streamlit**
- Deploy: **Hugging Face Spaces** (via GitHub or direct upload)

## Local Run
```bash
python -m venv .venv
source .venv/bin/activate
# Install torch for your platform (GPU or CPU), then:
pip install -r requirements.txt
streamlit run app.py
