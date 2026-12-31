# -*- coding: utf-8 -*-
"""
detection.py
低空无人机信号特征 —— 第三部分（M3 电子侦察：信号检测）
====================================================================
两类信号检测器（对同一观测窗做 H0/H1 二元检验）：
    1) 能量检测（ED）：帧平均能量 vs 卡方门限。
       —— 设定门限时计入“噪声功率不确定度”ru dB（保守抬高噪声假设），
          会产生经典的 SNR 墙（ED 在低 SNR 失效）。
    2) 循环前缀结构检测（CFD）：对图传 OFDM，利用循环前缀样本与其
       对应符号尾样本在时延=FFT 长度 L 处的重复关系（归一化相关）。
       —— 不依赖噪声功率，对噪声不确定度鲁棒，低 SNR 优于 ED。

====================================================================
文献依据（对应 uav-literature-list.html）
====================================================================
[#4] Robust Low-Cost Drone Detection and Classification in Low SNR
     Environments, S. Glüge et al., arXiv:2406.18624 (2024).
     —— 低 SNR 环境下无人机检测是核心难点；本文的 ED/CFD 对比即针对
        “低 SNR 弱信号检测”，并与该文谱图 CNN 路线形成呼应。
[#1] RFUAV（arXiv:2503.09033, 2025）：检测需利用无人机信号的体制结构，
     OFDM 循环前缀即典型可利用结构。
[#7] Securing the Skies 综述（arXiv:2504.11967, 2025）：低空监视的首要
     环节是可靠检测，噪声不确定性是实际系统的主要制约。
能量检测 SNR 墙结论源自经典检测理论（Tandra & Sahai, IEEE JSTSP 2008），
本文采用单侧保守噪声门限的渐近值。

Pf 为设计值。固定窗能量下 ED 实际虚警为零，独立复高斯对照见 validation.py。
依赖：numpy / scipy.stats
"""

import numpy as np
from scipy.stats import chi2


# ----------------------------------------------------------------------
# 能量检测（ED）
# ----------------------------------------------------------------------
def ed_statistic(y):
    """ED 检验统计量：观测窗 y 的平均能量。"""
    return float(np.mean(np.abs(np.asarray(y, dtype=np.complex128)) ** 2))


def ed_threshold(p_noise, n, pf, noise_uncertainty_db=0.0):
    """ED 门限：计入噪声功率不确定度 ru dB（保守用 ru·p_noise 作为设计噪声）。

    P(Sum > λ)=Pf，Sum ~ (ru·p_noise/2)·χ²(2n)；返回平均能量门限。
    """
    eta = 10 ** (noise_uncertainty_db / 10.0)
    return eta * p_noise * chi2.ppf(1 - pf, 2 * n) / (2 * n)


# ----------------------------------------------------------------------
# 循环平稳结构检测（CFD，基于 OFDM 循环前缀相关峰）
# ----------------------------------------------------------------------
def cfd_cp_statistic(y, lag=64):
    """归一化 CP 相关：测试时延=FFT 长度 L 处是否出现相关峰。

        γ = |Σ y[n]·y*[n-L]| / sqrt(Σ|y[n]|² · Σ|y[n-L]|²)
    CP 位于符号起点，复制的是有用符号末尾 CP_len 个样本，二者间隔为
    FFT 长度 L。其他同延迟相关信号也可能使 γ 增大。
    """
    y = np.asarray(y, dtype=np.complex128)
    n1 = y[:-lag]
    n2 = y[lag:]
    num = np.abs(np.vdot(n1, n2))
    den = np.sqrt(np.sum(np.abs(n1) ** 2) * np.sum(np.abs(n2) ** 2))
    return float(num / (den + 1e-30))


# ----------------------------------------------------------------------
# 统一蒙特卡洛：估计 ED 与 CFD 的 Pd~SNR 曲线
# ----------------------------------------------------------------------
def snr_wall_db(noise_uncertainty_db):
    """保守门限设计下 ED 的渐近 SNR 墙：1+SNR > eta 才可能检测 → SNR* = eta-1。"""
    eta = 10 ** (noise_uncertainty_db / 10.0)
    return float(10 * np.log10(eta - 1.0))


def detection_curve(sig_clean, fs, snr_db_list, pf=0.01, win=4096,
                    cfd_lag=64, noise_uncertainty_db=1.0, mc=400, n_cal=800,
                    rng=None):
    """对干净 OFDM 参考信号在不同 SNR 下估计 ED/CFD 检测概率 Pd。

    每次观测 = sig[:win] + 一次独立噪声实现；重复 mc 次取平均。
    CFD 门限用 n_cal 次纯噪声实现标定（99% 分位需要足够样本才稳定）。
    """
    if rng is None:
        rng = np.random.default_rng(2024)
    sig = np.asarray(sig_clean, dtype=np.complex128)
    p_sig = np.mean(np.abs(sig[:win]) ** 2)

    pd_ed, pd_cfd = [], []
    for snr in snr_db_list:
        p_noise = p_sig / (10 ** (snr / 10.0))
        lam_ed = ed_threshold(p_noise, win, pf, noise_uncertainty_db)
        thr_cfd = np.quantile(
            [cfd_cp_statistic(_noise(win, p_noise, rng), cfd_lag)
             for _ in range(n_cal)], 1 - pf)

        d_ed = d_cfd = 0
        for _ in range(mc):
            y = sig[:win] + _noise(win, p_noise, rng)
            d_ed += float(ed_statistic(y) > lam_ed)
            d_cfd += float(cfd_cp_statistic(y, cfd_lag) > thr_cfd)
        pd_ed.append(d_ed / mc)
        pd_cfd.append(d_cfd / mc)
    return dict(snr=snr_db_list, pd_ed=pd_ed, pd_cfd=pd_cfd,
                noise_uncertainty_db=noise_uncertainty_db,
                snr_wall_db=snr_wall_db(noise_uncertainty_db))


def _noise(n, p_noise, rng):
    """将复高斯向量缩放至固定窗平均功率，样本不再独立。"""
    z = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
    return z * np.sqrt(p_noise / np.mean(np.abs(z) ** 2))


# ----------------------------------------------------------------------
# 灵敏度判据：由 Pd~SNR 曲线插值求「达到给定检测概率所需的最低 SNR」
# ----------------------------------------------------------------------
def pd_crossing_snr(snr_db, pd, level=0.5):
    """返回 Pd 首次达到 level 处插值得到的 SNR(dB)。

    目的：不依赖 SNR 网格步长（原实现用「网格上 Pd>=10% 的最低点」，
    结果随步长与判据变化很大）。插值在 probit 域进行，因为 Pd~SNR 在
    过渡区近似为高斯累积分布，probit 域内接近线性，插值误差最小。

    ED 的过渡区极陡（约 0.07 dB），网格上直接取点会带来 dB 级误差，
    故统一用插值；Pd 在网格两端未跨越 level 时返回 None。
    """
    from scipy.special import erfinv
    snr_db = np.asarray(snr_db, dtype=float)
    pd = np.clip(np.asarray(pd, dtype=float), 1e-6, 1 - 1e-6)
    idx = np.where(pd >= level)[0]
    if idx.size == 0 or idx[0] == 0:
        return None
    i = int(idx[0])
    x0, x1 = snr_db[i - 1], snr_db[i]
    # probit 域线性插值
    y0 = np.sqrt(2.0) * erfinv(2 * pd[i - 1] - 1)
    y1 = np.sqrt(2.0) * erfinv(2 * pd[i] - 1)
    yt = np.sqrt(2.0) * erfinv(2 * level - 1)
    if y1 == y0:
        return float(x1)
    return float(x0 + (yt - y0) * (x1 - x0) / (y1 - y0))


def sensitivity_table(snr_db, pd_ed, pd_cfd, levels=(0.1, 0.5, 0.9)):
    """给出若干判据下 ED / CFD 的最低可检 SNR 与灵敏度增益(dB)。

    返回 {level: dict(ed=None|float, cfd=None|float, gain=None|float)}。
    增益定义：ED 所需 SNR − CFD 所需 SNR（正值表示 CFD 更灵敏）。
    """
    out = {}
    for lv in levels:
        e = pd_crossing_snr(snr_db, pd_ed, lv)
        c = pd_crossing_snr(snr_db, pd_cfd, lv)
        out[float(lv)] = dict(ed=e, cfd=c,
                              gain=(None if (e is None or c is None) else e - c))
    return out


# ----------------------------------------------------------------------
# 对照实验：CFD 的增益是否真的来自「循环前缀」这一结构？
# ----------------------------------------------------------------------
def gen_ofdm_variant(fs=25e6, fft_size=64, n_data_sub=52, cp_len=16,
                     n_symbols=200, fc_shift=1e6, mode="cp", seed=2024):
    """生成 OFDM 信号，prefix 有三种取法，用于隔离「循环前缀结构」的作用：

        mode='cp'     ：标准循环前缀（x[-cp_len:] 复制到符号前）
        mode='random' ：同样长度但内容为随机样本的前缀（无周期结构，开销相同）
        mode='none'   ：无前缀

    三类信号的调制方式、子载波数、功率、载频偏移完全一致，因此若 CFD 的
    增益来自循环前缀结构，则 'random' / 'none' 下应回落到虚警水平。
    """
    rng = np.random.default_rng(seed)
    half = n_data_sub // 2
    map_qpsk = {0: 1 + 1j, 1: 1 - 1j, 2: -1 + 1j, 3: -1 - 1j}
    cp = 0 if mode == "none" else cp_len
    sym_len = fft_size + cp
    out = np.zeros(n_symbols * sym_len, dtype=complex)
    for s in range(n_symbols):
        x = np.zeros(fft_size, dtype=complex)
        syms = np.array([map_qpsk[d] for d in rng.integers(0, 4, n_data_sub)]) / np.sqrt(2)
        x[1:1 + half] = syms[:half]
        x[fft_size - (n_data_sub - half):] = syms[half:]
        t_sym = np.fft.ifft(x, fft_size) * np.sqrt(fft_size)
        if mode == "cp":
            pre = t_sym[-cp_len:]
        elif mode == "random":
            pre = (rng.standard_normal(cp_len) + 1j * rng.standard_normal(cp_len))
            pre = pre / np.sqrt(2.0) * np.sqrt(np.mean(np.abs(t_sym) ** 2))
        else:
            pre = np.zeros(0, dtype=complex)
        out[s * sym_len:(s + 1) * sym_len] = np.concatenate([pre, t_sym])
    t = np.arange(out.size) / fs
    return out * np.exp(1j * 2 * np.pi * fc_shift * t)


def cp_control_experiment(snr_db_list=(-12, -10, -8, -6, -4), pf=0.01,
                          win=4096, cfd_lag=64, mc=300, n_cal=800,
                          noise_uncertainty_db=1.0, seed=2024):
    """对三种 prefix 取法分别跑 CFD，返回 Pd~SNR 曲线（隔离循环前缀的贡献）。"""
    res = {}
    for mode in ("cp", "random", "none"):
        sig = gen_ofdm_variant(mode=mode, seed=seed)
        r = detection_curve(sig, 25e6, list(snr_db_list), pf=pf, win=win,
                            cfd_lag=cfd_lag, noise_uncertainty_db=noise_uncertainty_db,
                            mc=mc, n_cal=n_cal,
                            rng=np.random.default_rng(seed + 1))
        res[mode] = dict(snr=list(r["snr"]), pd_cfd=list(r["pd_cfd"]),
                         pd50=pd_crossing_snr(r["snr"], r["pd_cfd"], 0.5))
    return res
