# RecycleAI
## recycle_ai
    cd recycle_ai && pip install -r requirements.txt
    python train.py data            # data/train/<class>/, data/val/<class>/
    streamlit run app.py
Class folder names should match the keys of BINS in model.py. The public TrashNet
dataset covers cardboard, glass, metal, paper, plastic and trash; organic and
hazardous images must be sourced separately. The metal sensor is simulated.
