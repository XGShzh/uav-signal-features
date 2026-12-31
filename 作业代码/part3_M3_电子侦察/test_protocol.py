"""在 M3 目录执行，检查信号生成、时延和两条输入路径。"""
import numpy as np
from identify import build_dataset, feature_vector
from dl_identify import build_image_dataset
from signal_models import generate_all, gen_ofdm
from channel import add_channel
from detection import cfd_cp_statistic

def check():
    x = gen_ofdm(fc_shift=0)[0].reshape(-1,80)
    np.testing.assert_allclose(x[:,:16],x[:,64:])
    assert cfd_cp_statistic(x.ravel(),64)>cfd_cp_statistic(x.ravel(),48)
    rng = np.random.default_rng(12)
    sigs = generate_all()
    a,y,_ = build_dataset(sigs,-12,2,rng)
    assert a.shape == (6,6) and np.isfinite(a).all()
    for seed in range(9):
        b,z,_ = build_image_dataset(sigs,-12,2,add_channel_fn=add_channel,seed=seed)
        assert b.shape == (6,24,24) and np.isfinite(b).all()
        np.testing.assert_array_equal(y,z)
    print("特征维数、循环前缀时延与随机样本生成检查通过")

if __name__ == "__main__":
    check()
