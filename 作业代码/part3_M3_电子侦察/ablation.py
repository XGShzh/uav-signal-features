"""复用主试验的种子顺序，只改变谱图压缩方式。"""
import json
from pathlib import Path
from dl_identify import evaluate_cnn_curve
from signal_models import generate_all
from channel import add_channel

def evaluate():
    curve = evaluate_cnn_curve(generate_all(), [-25,-18,-12], add_channel,
                               m_train_per_snr=14, m_test=50, epochs=35,
                               n_seeds=3, indexed=True)
    return {str(k):round(v["mean"]*100,1) for k,v in curve.items()}

if __name__ == "__main__":
    data = evaluate()
    print(data)
    Path(__file__).with_name("indexed.json").write_text(json.dumps(data), encoding="utf8")
