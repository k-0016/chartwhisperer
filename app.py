import os, re, json, uuid
from typing import Optional, Dict
import streamlit as st
from PIL import Image

# -------- Optional: silence LangSmith warnings --------
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_API_KEY"] = ""

# -------- Hugging Face token for gated models (optional) --------
try:
    from huggingface_hub import login
    HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
    if HF_TOKEN:
        login(HF_TOKEN)
except Exception:
    pass

# =========================
# LLaVA (Vision extractor)
# =========================
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

VISION_ID = "llava-hf/llava-1.5-7b-hf"  # works well; heavy on CPU
SYSTEM_PROMPT = (
    "You are ChartWhisperer, an expert at reading CHARTS/GRAPHS from images. "
    "Return machine-readable JSON ONLY, no commentary."
)
USER_PROMPT = """<image>
Extract a strict JSON object with:
- chart_type
- title
- x_axis {label, values}
- y_axis {label, unit}
- data: [{x,y}]
- notes
If multiple series: series: [{name, data:[{x,y}]}]
Respond with ONLY JSON.
"""

# Force use_fast=False to avoid tokenizer ModelWrapper parse issues
processor = AutoProcessor.from_pretrained(
    VISION_ID, trust_remote_code=True, use_fast=False
)
vision_model = LlavaForConditionalGeneration.from_pretrained(
    VISION_ID, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32, device_map="auto"
)

def extract_chart_json(img: Image.Image) -> dict:
    prompt = f"USER: {SYSTEM_PROMPT}\n{USER_PROMPT}\nASSISTANT:"
    inputs = processor(text=prompt, images=img, return_tensors="pt").to(vision_model.device)
    out = vision_model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,
        eos_token_id=processor.tokenizer.eos_token_id
    )
    txt = processor.decode(out[0], skip_special_tokens=True)

    # Trim wrappers and parse JSON robustly
    if "ASSISTANT:" in txt:
        txt = txt.split("ASSISTANT:")[-1].strip()
    try:
        return json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return {"error": "parse failed", "raw": txt}

# =========================
# Qwen (Reasoning LLM)
# =========================
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
REASON_ID = "Qwen/Qwen2.5-1.5B-Instruct"  # small, fast to load; upgrade to 7B later

tok = AutoTokenizer.from_pretrained(REASON_ID)
reason_model = AutoModelForCausalLM.from_pretrained(
    REASON_ID,
    device_map="auto",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
reason_pipe = pipeline(
    "text-generation",
    model=reason_model,
    tokenizer=tok,
    max_new_tokens=256,
    do_sample=False
)

# =========================
# LangChain Agent (ReAct)
# =========================
from pydantic import BaseModel
from langchain.tools import StructuredTool
from langchain_experimental.utilities import PythonREPL
from langchain_huggingface import HuggingFacePipeline
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor

IMAGE_STORE: Dict[str, Image.Image] = {}

class VisionArgs(BaseModel):
    image_id: str
    question: Optional[str] = None

def vision_tool_fn(image_id: str, question: Optional[str] = None) -> str:
    img = IMAGE_STORE.get(image_id)
    if not img:
        return "ERROR: no such image_id"
    data = extract_chart_json(img)
    if question:
        data["notes"] = (data.get("notes") or "") + f" | user_question: {question}"
    return json.dumps(data)

vision_tool = StructuredTool.from_function(
    func=vision_tool_fn,
    name="chart_vision",
    description="Extract structured JSON from a chart image by ID",
    args_schema=VisionArgs
)

class PyArgs(BaseModel):
    code: str

def python_tool_fn(code: str) -> str:
    forbidden = ["import os","open(","subprocess","socket","requests","__import__"]
    if any(bad in code for bad in forbidden):
        return "SECURITY_ERROR"
    return str(PythonREPL().run(code))

python_tool = StructuredTool.from_function(
    func=python_tool_fn,
    name="python_calc",
    description="Run small math snippets (percentages, sums). No I/O.",
    args_schema=PyArgs
)

llm = HuggingFacePipeline(pipeline=reason_pipe)
template = hub.pull("hwchase17/react")
rules = """
You are ChartWhisperer.
- Always call chart_vision(image_id, question?) first to extract JSON.
- Use python_calc(code) for any math.
- NEVER output Final Answer until after tool use is finished.
- NEVER mix Final Answer and Action in the same step.
- Final Answer must come ONLY at the end.
"""
prompt = template.partial(instructions=rules)
agent = create_react_agent(llm, [vision_tool, python_tool], prompt)
agent_exec = AgentExecutor(agent=agent, tools=[vision_tool, python_tool], verbose=False, handle_parsing_errors=True)

# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="ChartWhisperer", page_icon="📊", layout="wide")
st.title("📊 ChartWhisperer")
st.caption("Analyze chart images using open-source models. LLaVA (vision) + Qwen (reasoning).")

uploaded = st.file_uploader("Upload a chart image (png/jpg)", type=["png","jpg","jpeg"])
question = st.text_input("Your question", placeholder="e.g., What is the percent increase from Q1 to Q3?")

col1, col2 = st.columns(2)
with col1:
    run = st.button("Analyze")
with col2:
    st.markdown("[Docs: Hugging Face Spaces](https://huggingface.co/spaces)")

if uploaded:
    try:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Uploaded chart", use_column_width=True)
    except Exception as e:
        st.error(f"Failed to read image: {e}")
        img = None

if run:
    if not uploaded or not question:
        st.warning("Please upload an image and enter a question.")
    else:
        img_id = str(uuid.uuid4())
        IMAGE_STORE[img_id] = img
        with st.spinner("Thinking..."):
            try:
                res = agent_exec.invoke({"input": f"The image_id is {img_id}. Question: {question}"})
                st.subheader("✅ Final Answer")
                st.success(res["output"])
                # show extracted JSON
                with st.expander("📄 Extracted Chart JSON"):
                    st.code(vision_tool_fn(img_id, question), language="json")
            except Exception as e:
                st.error(str(e))
