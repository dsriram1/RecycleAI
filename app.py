"""streamlit run app.py"""
import streamlit as st, torch
from PIL import Image
from model import build, decide, EVAL_TF

@st.cache_resource
def load():
    ck = torch.load("model.pt", map_location="cpu")
    m = build(ck["arch"], len(ck["classes"]), pretrained=False)
    m.load_state_dict(ck["state"]); m.eval()
    return m, ck["classes"]

st.title("RecycleAI")
metal = st.checkbox("Metal sensor triggered (simulated)")
f = st.file_uploader("Waste photo", type=["jpg", "jpeg", "png"])
if f:
    img = Image.open(f).convert("RGB"); st.image(img, width=300)
    model, classes = load()
    with torch.no_grad():
        p = model(EVAL_TF(img)[None]).softmax(1)[0]
    conf, i = p.max(0)
    label, where = decide(classes[i], conf.item(), metal)
    st.subheader(f"{label}: {where}")
    st.caption(f"Camera model: {classes[i]} ({conf.item():.0%})")
