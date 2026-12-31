"""独立校准/验证噪声，比较已知噪声功率和保守门限。"""
import numpy as np
from detection import ed_threshold, pd_crossing_snr, cfd_cp_statistic

def validate(signal, lag=64, n=4096):
    rng = np.random.default_rng(12345)
    x = signal[:n]
    x = x / np.sqrt(np.mean(abs(x)**2))
    def noise():
        return (rng.normal(size=n)+1j*rng.normal(size=n))/np.sqrt(2)
    threshold = np.quantile([cfd_cp_statistic(noise(),lag) for _ in range(5000)],.99)
    limits = np.array([ed_threshold(1,n,.01,d) for d in [0,1]]+[threshold])
    def estimate(amp, count):
        hits = np.zeros(3)
        for _ in range(count):
            y = noise()+amp*x
            e = np.mean(abs(y)**2)
            hits += np.array([e,e,cfd_cp_statistic(y,lag)]) > limits
        return hits/count
    snrs = np.arange(-18.,-3.99,.5)
    pf = estimate(0,10000)
    pd = np.array([estimate(10**(s/20),400) for s in snrs])
    return {name:dict(pf=float(pf[i]),pd50=pd_crossing_snr(snrs,pd[:,i]))
            for i,name in enumerate(["known","conservative","cp"])}

if __name__ == "__main__":
    from pathlib import Path
    import json,sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"part1_M1_信号建模"))
    from signal_models import generate_all
    result = validate(generate_all()["ofdm"]["sig"])
    print(result)
    Path(__file__).with_name("validation.json").write_text(json.dumps(result),encoding="utf8")
