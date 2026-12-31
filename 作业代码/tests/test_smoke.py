# -*- coding: utf-8 -*-
"""冒烟测试：不跑全流程，只验证关键函数的行为契约与两条回归点。

用法（在 作业代码 目录下）：
    python tests/test_smoke.py
依赖：numpy, scipy（其余用各模块自带），不需要 pytest。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(BASE, 'part1_M1_信号建模'),
                os.path.join(BASE, 'part2_M2_信号特征分析'),
                os.path.join(BASE, 'part3_M3_电子侦察'),
                os.path.join(BASE, 'part4_M4_电子干扰'),
                os.path.join(BASE, 'part5_M5_电子反干扰')]

import numpy as np

FAILS = []


def check(name, fn):
    try:
        fn()
        print(f'  PASS  {name}')
    except AssertionError as e:
        FAILS.append((name, str(e)))
        print(f'  FAIL  {name}: {e}')
    except Exception as e:
        FAILS.append((name, f'{type(e).__name__}: {e}'))
        print(f'  ERROR {name}: {type(e).__name__}: {e}')


# ---------------------------------------------------------------- M1
def t_ca_code():
    from signal_models import ca_code
    c1 = ca_code(1)
    assert c1.shape == (1023,), c1.shape
    assert set(np.unique(c1)) == {-1, 1}
    # 不同 SV 必须是不同的码
    assert not np.array_equal(ca_code(1), ca_code(2))
    # 未实现的 SV 必须报错，而不是静默回退到 PRN1
    for bad in (0, 10, 32):
        try:
            ca_code(bad)
        except ValueError:
            continue
        raise AssertionError(f'ca_code({bad}) 未抛 ValueError（静默回退）')


def t_gfsk_roundtrip():
    from signal_models import gfsk_modulate
    from jamming import gfsk_demod
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, size=40) * 2 - 1
    tx = gfsk_modulate(bits, sps=8, h=0.5, bt=1.0)
    got, _ = gfsk_demod(tx, 8, 0.5)
    m = min(len(got), bits.size)
    assert np.mean(got[:m] != bits[:m]) == 0.0, '无噪 GFSK 调制/解调往返有误码'


def t_gfsk_ber_mc():
    """gfsk_ber_mc 是 M4 的单点 BER 自检工具（波形级曲线不直接调用它）。"""
    from jamming import gfsk_ber_mc
    lo = gfsk_ber_mc(2000, 10.0, sps=8, seed=1)
    hi = gfsk_ber_mc(2000, 20.0, sps=8, seed=1)
    assert 0.0 <= hi <= lo <= 0.5, f'BER 随 Eb/N0 未单调下降: {lo} -> {hi}'
    assert hi < 1e-2, f'高 Eb/N0 下 BER 仍偏高: {hi}'


# ---------------------------------------------------------------- M2
def t_cfo_compensation():
    """回归测试：CP 频偏估计的符号必须正确——注入已知 CFO，补偿后残余应≈0。"""
    from signal_models import gen_ofdm
    from features import ofdm_demod
    sig, t, symbols, p = gen_ofdm()
    fs, L, CP, ND = p['fs'], p['fft_size'], p['cp_len'], p['n_data_sub']
    sym_len = L + CP
    fc = p['fc_shift']
    base = sig * np.exp(-1j * 2 * np.pi * fc * t)
    for f0 in (800.0, -800.0):
        y = base * np.exp(1j * 2 * np.pi * f0 * t)
        n_sym = len(y) // sym_len
        # 与 features.ofdm_demod 相同的估计式
        ang = [np.angle(np.vdot(y[s * sym_len + sym_len - CP:(s + 1) * sym_len],
                               y[s * sym_len:s * sym_len + CP]))
               for s in range(n_sym)]
        cfo = -np.mean(ang) * fs / (2 * np.pi * L)
        assert abs(cfo - f0) < 50, f'CFO 估计符号/量值错误: 注入 {f0}, 估出 {cfo:.1f}'
        yc = y * np.exp(-1j * 2 * np.pi * cfo * t)
        # 残余 CFO 用符号间公共相位漂移估计
        ph = []
        half = ND // 2
        hi = np.arange(1, 1 + half)
        lo = np.arange(L - (ND - half), L)
        for s in range(n_sym):
            X = np.fft.fft(yc[s * sym_len + CP:(s + 1) * sym_len], L)
            v = np.concatenate([X[hi], X[lo]])
            ref = np.concatenate([symbols[s][:half], symbols[s][half:]])
            ph.append(np.angle(np.mean(v * np.conj(ref))))
        slope = np.polyfit(np.arange(len(ph)), np.unwrap(ph), 1)[0]
        resid = slope * fs / (2 * np.pi * sym_len)
        assert abs(resid) < 100, f'补偿后残余 CFO 仍达 {resid:.0f} Hz（应为≈0）'


def t_evm_monotonic():
    from signal_models import gen_ofdm
    from features import ofdm_demod, compute_evm
    from channel import add_channel
    sig, t, symbols, p = gen_ofdm()
    ref = np.stack(symbols)
    evms = []
    for snr in (25.0, 10.0):
        rx, _ = add_channel(sig, p['fs'], snr_db=snr, use_multipath=False, seed=11)
        z = ofdm_demod(rx, p['fs'], p['fft_size'], p['cp_len'],
                       p['n_data_sub'], p['fc_shift'])
        evms.append(compute_evm(ref, z)[0])
    assert evms[0] < evms[1], f'EVM 未随 SNR 下降: {evms}'


# ---------------------------------------------------------------- M3
def t_detection_runs():
    from signal_models import gen_ofdm
    from detection import detection_curve, snr_wall_db
    sig, t, symbols, p = gen_ofdm()
    r = detection_curve(sig, p['fs'], [-10.0, -6.0], pf=0.01, mc=40, n_cal=200,
                        cfd_lag=p['fft_size'])
    assert len(r['pd_ed']) == 2 and len(r['pd_cfd']) == 2
    assert all(0.0 <= v <= 1.0 for v in r['pd_cfd'])
    assert abs(snr_wall_db(1.0) - (-5.868)) < 0.01


def t_stft_image():
    from signal_models import gen_ofdm
    from dl_identify import stft_image, _block_mean
    sig, t, symbols, p = gen_ofdm()
    img = stft_image(sig[:100000], p['fs'], 24, 24)
    assert img.shape == (24, 24), img.shape
    assert abs(float(img.mean())) < 1e-6 and abs(float(img.std()) - 1.0) < 1e-3
    # 块均值：常量数组降采样后仍为常量（抽索引也满足，但这里验证形状与取值）
    A = np.ones((256, 1559))
    assert _block_mean(A, 24, 24).shape == (24, 24)
    B = np.zeros((256, 1559)); B[0:11, :] = 10.0        # 只有最上面几行有能量
    out = _block_mean(B, 24, 24)
    assert out[0, 0] > 0.0, '块均值丢掉了窄带（仅少数频点有能量）的信息'


# ---------------------------------------------------------------- M4
def t_jamming_short_run():
    from jamming import fhss_ber_curve, jsr_at_ber
    JSR = np.array([-20.0, 10.0])
    b = fhss_ber_curve(JSR, 20.0, 100e3, 10e6, jam_type='follow', n_hop=60, seed=1)
    assert b.shape == JSR.shape
    assert np.all((b >= 0) & (b <= 1)), b
    assert b[0] <= b[1], f'BER 未随 JSR 上升: {b}'
    assert jsr_at_ber(np.array([0.0, 1.0, 2.0]), np.array([1e-3, 1e-2, 1e-1])) is not None


def t_gnss_error():
    from jamming import gnss_position_error, gnss_cn0
    e_j = gnss_position_error(np.array([0.0, 30.0]), mode='jamming')
    assert e_j[0] < 10 and e_j[1] > 100, f'压制误差随 JSR 未发散: {e_j}'
    # 欺骗：极低 JSR 时几乎未被捕获（≈基线 2 m），高 JSR 时被牵引到 ≈30 m
    e_s = gnss_position_error(np.array([-20.0, 30.0]), mode='spoof')
    assert abs(e_s[0] - 2.0) < 0.5, f'低 JSR 下欺骗误差应≈基线 2 m: {e_s[0]:.2f}'
    assert abs(e_s[1] - 30.0) < 1.0, f'高 JSR 下欺骗误差应≈30 m: {e_s[1]:.2f}'
    # 单调性：误差随 JSR 单调上升
    e = gnss_position_error(np.arange(-20.0, 30.1, 1.0), mode='spoof')
    assert np.all(np.diff(e) >= -1e-12), '欺骗误差未随 JSR 单调上升'
    # C/N0 退化式：无干扰时回到标称 45 dB-Hz；JSR=0 dB（干扰=信号）时降 3 dB
    assert abs(gnss_cn0(-50.0) - 45.0) < 1e-3
    assert abs(gnss_cn0(0.0) - (45.0 - 10 * np.log10(2))) < 1e-9


# ---------------------------------------------------------------- M5
def t_availability():
    from ecm import static_pattern_availability, steady_availability
    pat = np.array([0, 1, 2, 0, 1, 2] * 50)
    a = static_pattern_availability(pat, [1])
    assert len(a) == len(pat)
    # 被干扰信道号超出图案取值范围时不能抛 IndexError
    a2 = static_pattern_availability(pat, [5])
    assert abs(float(a2[-1]) - 1.0) < 1e-12
    assert abs(steady_availability(pat, [1]) - 2 / 3) < 1e-9


def t_q_learning():
    from ecm import q_learning_afh
    ch, av = q_learning_afh(16, [0, 1, 2, 3], n_hop=2000, seed=0)
    assert len(ch) == 2000 and len(av) == 2000
    assert 0.0 <= float(av[-500:].mean()) <= 1.0


def t_spoof_experiment():
    from ecm import spoof_detect_experiment
    d = spoof_detect_experiment(np.arange(-10.0, 10.01, 1.0), n_mc=2000, seed=1)
    assert set(d) == {'power', 'correlation', 'ins'}
    for m, v in d.items():
        assert 0.5 <= v['auc'] <= 1.0, f'{m} AUC 异常: {v["auc"]}'
        assert len(v['pd']) == 21
    # 机理上惯导一致性应优于功率异常
    assert d['ins']['auc'] > d['power']['auc']


def t_nav_error():
    from ecm import navigation_error_vs_time
    t = np.linspace(0, 20, 200)
    for mode in ('none', 'detect', 'ins'):
        e = navigation_error_vs_time(t, mode)
        assert e.shape == t.shape and np.all(e >= 0)


if __name__ == '__main__':
    print('== M1 ==')
    check('ca_code 形状/取值/未实现 SV 报错', t_ca_code)
    check('GFSK 调制-解调往返', t_gfsk_roundtrip)
    check('gfsk_ber_mc 随 Eb/N0 单调', t_gfsk_ber_mc)
    print('== M2 ==')
    check('CP 频偏估计符号（回归）', t_cfo_compensation)
    check('EVM 随 SNR 单调', t_evm_monotonic)
    print('== M3 ==')
    check('检测曲线与 SNR 墙', t_detection_runs)
    check('谱图块均值降采样', t_stft_image)
    print('== M4 ==')
    check('波形级干扰 BER 曲线（60 跳）', t_jamming_short_run)
    check('GNSS 欺骗/压制误差', t_gnss_error)
    print('== M5 ==')
    check('可用度（含越界信道）', t_availability)
    check('Q-learning 自适应跳频', t_q_learning)
    check('欺骗检测蒙特卡洛实验', t_spoof_experiment)
    check('导航误差时域演化', t_nav_error)
    print()
    if FAILS:
        print(f'共 {len(FAILS)} 项失败：')
        for n, e in FAILS:
            print(f'  - {n}: {e}')
        sys.exit(1)
    print('全部通过。')
