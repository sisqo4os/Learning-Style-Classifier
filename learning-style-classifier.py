"""
learning-style-classifier.py  —  OpenGradient Verifiable AI Model #077
==========================================================
NAME    : Learning Style Classifier
DESC    : Classifies a learner's dominant learning style from preference signals.
USE     : Personalized EdTech, tutoring platforms, curriculum design.

INPUT   : 'learn_feat'  shape [1, 4]  float32
#   [0] visual_preference
#   [1] auditory_preference
#   [2] reading_preference
#   [3] kinesthetic_preference
OUTPUT  : 'style_scores'  shape [1, 4]  float32
#   [0] visual
#   [1] auditory
#   [2] reading
#   [3] kinesthetic

ARCH    : learn_feat[1,4] -> MatMul W[4,4] -> Add B[1,4] -> Sigmoid -> style_scores[1,4]
OPSET   : 13  |  IR: 7

PLAYGROUND JSON:
  {"learn_feat": [[0.0, 0.0, 0.0, 0.0]]}

RUN     : pip install opengradient python-dotenv numpy && python learning-style-classifier.py
"""
import os, numpy as np
from dotenv import load_dotenv
load_dotenv()

PRIVATE_KEY   = os.getenv("PRIVATE_KEY", "0xYOUR_PRIVATE_KEY")
MODEL_CID     = os.getenv("MODEL_CID_077", os.getenv("MODEL_CID", "PASTE_CID_MODEL_077"))
FEATURE_NAMES = ['visual_preference', 'auditory_preference', 'reading_preference', 'kinesthetic_preference']
OUTPUT_NAMES  = ['visual', 'auditory', 'reading', 'kinesthetic']
IN_NAME       = 'learn_feat'
OUT_NAME      = 'style_scores'


def extract(values):
    assert len(values)==4, f"Need 4 values, got {len(values)}"
    return np.array([values], dtype=np.float32)


def run_local(values):
    W = np.array([[2.0, -0.3, -0.3, -0.3], [-0.3, 2.0, -0.3, -0.3], [-0.3, -0.3, 2.0, -0.3], [-0.3, -0.3, -0.3, 2.0]], dtype=np.float32)
    B = np.array([[0.1, 0.1, 0.1, 0.1]], dtype=np.float32)
    s = (1/(1+np.exp(-(extract(values)@W+B)))).flatten()
    t = int(np.argmax(s))
    return {"scores":{n:round(float(v),4) for n,v in zip(OUTPUT_NAMES,s)},
            "prediction":OUTPUT_NAMES[t] if len(OUTPUT_NAMES)>1 else round(float(s[0]),4),
            "confidence":round(float(s[t]),4),"tx_hash":"LOCAL","mode":"local"}


def run_onchain(values):
    import opengradient as og
    c = og.Client(private_key=PRIVATE_KEY)
    r = c.inference.infer(model_cid=MODEL_CID,
            model_input={IN_NAME: extract(values)},
            inference_mode=og.InferenceMode.VANILLA)
    raw = r.model_output.get(OUT_NAME) or list(r.model_output.values())[0]
    s   = np.array(raw).flatten()
    t   = int(np.argmax(s))
    return {"scores":{n:round(float(v),4) for n,v in zip(OUTPUT_NAMES,s)},
            "prediction":OUTPUT_NAMES[t] if len(OUTPUT_NAMES)>1 else round(float(s[0]),4),
            "confidence":round(float(s[t]),4),
            "tx_hash":r.transaction_hash,
            "explorer":f"https://explorer.opengradient.ai/tx/{r.transaction_hash}",
            "mode":"onchain"}


def show(res, vals):
    print(f"\n  #077 Learning Style Classifier")
    for n,v in zip(FEATURE_NAMES,vals): print(f"    {n:<38} = {v}")
    print(f"  Prediction : {res['prediction']}")
    print(f"  Confidence : {res['confidence']:.1%}")
    print(f"  Scores     : {res['scores']}")
    if res["mode"]=="onchain":
        print(f"  TX Hash    : {res['tx_hash']}")
        print(f"  Explorer   : {res.get('explorer','')}")
    else: print("  [LOCAL MODE — add .env with PRIVATE_KEY + MODEL_CID_077]")


def main():
    use_chain = PRIVATE_KEY!="0xYOUR_PRIVATE_KEY" and MODEL_CID!="PASTE_CID_MODEL_077"
    sample = [1.0, 1.0, 1.0, 1.0]
    res = run_onchain(sample) if use_chain else run_local(sample)
    show(res, sample)
    while True:
        try: raw = input(f"  Input (4 values): ").strip()
        except (EOFError,KeyboardInterrupt): break
        if raw.lower() in ("q","quit"): break
        try:
            vals = [float(x.strip()) for x in raw.split(",")]
            show(run_onchain(vals) if use_chain else run_local(vals), vals)
        except Exception as e: print(f"  Error: {e}")

if __name__=="__main__": main()