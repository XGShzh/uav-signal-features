# -*- coding: utf-8 -*-
"""
run_part5.py
低空无人机信号特征 —— 第五部分（M5 电子反干扰）主入口
====================================================================
用 M2 特征为三类链路设计并评估电子防护：

    fig1_自适应跳频_抗干扰.png
        遥控 FHSS：固定跳频表 / 均匀伪随机 / 混沌跳频 / RL 自适应跳频
        （左）学习曲线（链路可用度 vs 跳数）
        （右）稳态可用度 vs 被干扰信道占比
    fig2_欺骗检测_Pd_JSR.png
        导航 GNSS：欺骗检测三条路线（功率异常 / 相关峰 / 惯导一致性）
    fig3_防护前后导航误差.png
        导航 GNSS：无防护 / 检测剔除 / 惯导辅助 三种策略的误差时域演化

文献依据
--------
[#11] SemperFi（arXiv:2105.01860）—— 惯导辅助抗欺骗
[#12] GPS-Spoofing Attack Detection（arXiv:2301.12766）—— 一致性/功率检测
[#13] Chaotic-FH（IEEE Access 2024）—— 混沌跳频
[#14] Adaptive RL-Based FHSS（Preprints 202605.1672）—— Q-learning 自适应跳频
[#9]  GNSS 干扰/欺骗综述（IEEE COMST 2026）—— 反欺骗技术路线

用法：
    python run_part5.py
依赖：numpy / matplotlib
"""

import os

_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
_FIG_DIR = os.path.join(_MODULE_DIR, "figures")
os.environ["MPLCONFIGDIR"] = os.path.join(_MODULE_DIR, ".mplcache")

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from ecm import (processing_gain_fhss, processing_gain_dsss,
                 hop_pattern_uniform, hop_pattern_fixed_table,
                 hop_pattern_chaotic, q_learning_afh,
                 static_pattern_availability, steady_availability,
                 spoof_detect_experiment, SPOOF_DETECT_MODEL,
                 navigation_error_vs_time)

for _f in ["Microsoft YaHei", "SimHei", "KaiTi"]:
    if any(_f.lower() in f.lower() for f in matplotlib.font_manager.get_font_names()):
        plt.rcParams["font.sans-serif"] = [_f]
        break
plt.rcParams["axes.unicode_minus"] = False
# 图内字号与 figsize 配套：figsize 宽度 ≈ 报告里的印刷宽度（英寸），
# 使图内文字在论文中保持 8pt 左右（否则大图缩小后文字会不可读）
plt.rcParams["font.size"] = 8
plt.rcParams["axes.titlesize"] = 9
plt.rcParams["axes.labelsize"] = 8.5
plt.rcParams["xtick.labelsize"] = 7.5
plt.rcParams["ytick.labelsize"] = 7.5
plt.rcParams["legend.fontsize"] = 7
plt.rcParams["figure.titlesize"] = 10


def savefig(fig, name, tight=True):
    os.makedirs(_FIG_DIR, exist_ok=True)
    path = os.path.join(_FIG_DIR, name)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[已保存] {path}")


def main():
    # ================= 处理增益（报告引用） =================
    g_fhss = processing_gain_fhss(10e6, 100e3)
    g_dsss = processing_gain_dsss(1.023e6, 50.0)
    print(">>> 处理增益：FHSS = %.1f dB（10MHz/100kHz）；"
          "DSSS(GPS C/A) = %.1f dB（1.023Mchip/50bps）" % (g_fhss, g_dsss))

    # ================= 1) 自适应跳频抗干扰 =================
    N_CH = 64
    N_HOP = 20000
    WINDOW = 200
    # 场景：静态部分频带干扰机占据 20 个信道（31%）
    n_jam = 20
    rng = np.random.default_rng(2024)
    jammed = rng.choice(N_CH, size=n_jam, replace=False)

    pat_fixed = hop_pattern_fixed_table(N_HOP, N_CH, seed=1)
    pat_uniform = hop_pattern_uniform(N_HOP, N_CH, seed=2)
    pat_chaotic = hop_pattern_chaotic(N_HOP, N_CH, seed=3)
    # RL 自适应跳频：Q-learning 的稳态可用度与随机种子有关（ε-greedy 的
    # 探索是随机的），单跑一个种子会给出偏乐观/偏悲观的点估计。
    # 这里跑多个种子，报告「均值 ± 范围」。
    RL_SEEDS = [4, 14, 24, 34, 44]
    rl_runs = []
    for sd in RL_SEEDS:
        _, a = q_learning_afh(N_CH, jammed, n_hop=N_HOP, seed=sd)
        rl_runs.append(a)
    rl_runs = np.stack(rl_runs)                       # (n_seeds, N_HOP)
    avail_rl = rl_runs.mean(axis=0)                   # 多种子平均学习曲线
    rl_tail = rl_runs[:, -2000:].mean(axis=1)         # 每个种子的稳态可用度

    avail_fixed = static_pattern_availability(pat_fixed, jammed, WINDOW)
    avail_uniform = static_pattern_availability(pat_uniform, jammed, WINDOW)
    avail_chaotic = static_pattern_availability(pat_chaotic, jammed, WINDOW)

    print(">>> 抗干扰：静态部分频带干扰占 %d/%d 信道" % (n_jam, N_CH))
    for nm, a in [("固定跳频表", avail_fixed), ("均匀伪随机", avail_uniform),
                  ("混沌跳频", avail_chaotic), ("RL 自适应", avail_rl)]:
        print("    %-8s 稳态可用度 = %.3f" % (nm, a[-2000:].mean()))

    # 稳态可用度 vs 被干扰信道占比（RL 同样取多种子平均，避免单种子偏乐观）
    ratios = np.arange(0.05, 0.65, 0.05)
    sweep_rng = np.random.default_rng(7)
    curves = {"固定跳频表": [], "均匀伪随机": [], "混沌跳频": [], "RL 自适应": []}
    for rho in ratios:
        nj = max(1, int(round(rho * N_CH)))
        js = sweep_rng.choice(N_CH, size=nj, replace=False)
        curves["固定跳频表"].append(steady_availability(pat_fixed, js))
        curves["均匀伪随机"].append(steady_availability(pat_uniform, js))
        curves["混沌跳频"].append(steady_availability(pat_chaotic, js))
        vals = [float(q_learning_afh(N_CH, js, n_hop=6000, seed=sd)[1][-2000:].mean())
                for sd in (5, 15, 25)]
        curves["RL 自适应"].append(float(np.mean(vals)))

    # 图例统一放到图下方（共享），避免在小尺寸下把两条曲线的数据区遮住
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.95), layout="constrained")
    styles = {
        "RL 自适应":   ("-", "C2", 1.8),
        "混沌跳频":    ("-.", "C3", 1.3),
        "均匀伪随机":  ("--", "C0", 1.3),
        "固定跳频表":  (":", "C1", 1.3),
    }
    # 左：学习曲线
    axL = axes[0]
    axL.plot(np.arange(N_HOP), avail_fixed * 100, **dict(
        color=styles["固定跳频表"][1], ls=styles["固定跳频表"][0], lw=styles["固定跳频表"][2]))
    axL.plot(np.arange(N_HOP), avail_uniform * 100, **dict(
        color=styles["均匀伪随机"][1], ls=styles["均匀伪随机"][0], lw=styles["均匀伪随机"][2]))
    axL.plot(np.arange(N_HOP), avail_chaotic * 100, **dict(
        color=styles["混沌跳频"][1], ls=styles["混沌跳频"][0], lw=styles["混沌跳频"][2]))
    axL.plot(np.arange(N_HOP), avail_rl * 100, **dict(
        color=styles["RL 自适应"][1], ls=styles["RL 自适应"][0], lw=styles["RL 自适应"][2]))
    axL.set_xscale("log")
    axL.set_xlabel("跳数")
    axL.set_ylabel("链路可用度 (%)")
    axL.set_title("学习曲线（干扰占 20/64 信道）", fontsize=8)
    axL.grid(alpha=0.3)
    axL.set_ylim(0, 105)

    # 右：稳态可用度 vs 被干扰信道占比
    axR = axes[1]
    for nm in ["固定跳频表", "均匀伪随机", "混沌跳频", "RL 自适应"]:
        axR.plot(ratios * 100, np.array(curves[nm]) * 100,
                 color=styles[nm][1], ls=styles[nm][0],
                 lw=styles[nm][2], marker="o", ms=2.2)
    axR.plot(ratios * 100, (1 - ratios) * 100, color="0.6", ls="",
             marker="x", ms=3.0)
    axR.set_xlabel("被干扰信道占比 (%)")
    axR.set_ylabel("稳态可用度 (%)")
    axR.set_title("稳态可用度 vs 干扰占比", fontsize=8)
    axR.grid(alpha=0.3)
    axR.set_ylim(0, 105)

    # 共享图例：放在两幅子图下方
    handles = [plt.Line2D([], [], color=styles[nm][1], ls=styles[nm][0],
                          lw=max(styles[nm][2], 1.3), marker="o", ms=2.5)
               for nm in ["固定跳频表", "均匀伪随机", "混沌跳频", "RL 自适应"]]
    handles.append(plt.Line2D([], [], color="0.6", ls="", marker="x", ms=3.5))
    fig.legend(handles,
               ["固定表（周期重复）", "均匀伪随机（基线）",
                "混沌跳频（无周期）", "RL 自适应（Q-learning）",
                "理论基线 $1-\\rho$"],
               loc="outside lower center", ncol=3, fontsize=7,
               frameon=False, handlelength=1.6, columnspacing=1.0)
    fig.suptitle("遥控链路抗干扰：跳频图案与 RL 自适应跳频", fontsize=9)
    savefig(fig, "fig1_自适应跳频_抗干扰.png", tight=False)
    plt.close(fig)

    # ================= 2) 欺骗检测 Pd–JSR（蒙特卡洛检测实验） =================
    # 三条路线各自构造检验统计量，用纯噪声（H0）分位数定门限，
    # Pd 由 H1 经验分布给出，AUC 由 H0/H1 合并后的秩统计量算出。
    JSR = np.arange(-15.0, 20.01, 0.25)
    print(">>> 欺骗检测蒙特卡洛实验（n_mc=20000/点，Pf=%.2f）…"
          % SPOOF_DETECT_MODEL["pf"])
    det = spoof_detect_experiment(JSR, n_mc=20000, seed=2024)
    methods = [("power", "功率异常检测", "C1"),
               ("correlation", "相关峰特征检测", "C0"),
               ("ins", "惯导一致性检测", "C2")]
    for key, lab, _ in methods:
        d = det[key]
        print(f"    {lab}：Pd=50% @ {d['pd50_jsr_db']:+.2f} dB，AUC = {d['auc']:.3f}")

    fig, ax = plt.subplots(figsize=(5.6, 3.52))
    for key, lab, col in methods:
        pd = np.asarray(det[key]["pd"]) * 100
        ax.plot(JSR, pd, lw=1.8, color=col,
                label=f"{lab}（AUC≈{det[key]['auc']:.2f}）")
    ax.axhline(50, color="0.6", ls=":", lw=1.0)
    ax.axhline(90, color="0.6", ls=":", lw=1.0)
    ax.text(JSR[0] + 0.5, 51.5, "Pd=50%", fontsize=8.5, color="0.4")
    ax.text(JSR[0] + 0.5, 91.5, "Pd=90%", fontsize=8.5, color="0.4")
    for key, _, col in methods:
        v = det[key]["pd50_jsr_db"]
        if v is not None:
            ax.plot([v], [50], marker="v", ms=7, color=col, zorder=5)
    ax.set_xlabel("干信比 JSR (dB)")
    ax.set_ylabel("欺骗检测概率 Pd (%)")
    ax.set_title("导航 GNSS 欺骗检测：三条技术路线（蒙特卡洛检测实验，Pf=1%）")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1,
              fontsize=8.5, frameon=False)
    ax.set_ylim(0, 105)
    ax.annotate("惯导一致性：以 IMU 短时递推位置为\n独立参考，牵引初起即可察觉",
                xy=(det["ins"]["pd50_jsr_db"], 50), xytext=(JSR[0] + 0.5, 28),
                fontsize=8.5, color="C2",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="->", color="C2", lw=0.8))
    ax.annotate("功率异常：需欺骗功率\n显著强于真实信号",
                xy=(det["power"]["pd50_jsr_db"], 50), xytext=(8, 58),
                fontsize=8.5, color="C1", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="->", color="C1", lw=0.8))
    savefig(fig, "fig2_欺骗检测_Pd_JSR.png")
    plt.close(fig)

    # ================= 3) 防护前后导航误差（时域） =================
    t = np.linspace(0, 20, 1000)
    fig, ax = plt.subplots(figsize=(5.6, 3.44))
    ax.plot(t, navigation_error_vs_time(t, "none"), "s-", ms=2.5, lw=1.8,
            color="C3", label="无防护：被牵引到 ≈30 m（隐蔽失守）")
    ax.plot(t, navigation_error_vs_time(t, "detect"), "o--", ms=2.5, lw=1.8,
            color="C0", label="检测并剔除欺骗（相关峰/功率，检测延时 ≈1 s）")
    ax.plot(t, navigation_error_vs_time(t, "ins"), "^-", ms=2.5, lw=2.0,
            color="C2", label="惯导辅助一致性检测（IMU 桥接，误差全程受控）")
    ax.axvline(0, color="0.6", lw=1.0, ls=":")
    ax.annotate("欺骗开始", xy=(0.2, 28), fontsize=9, color="0.4")
    ax.axhline(30, color="0.75", ls=":", lw=1.0)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("导航定位误差 (m)")
    ax.set_title("导航 GNSS 抗欺骗：防护策略前后定位误差对比")
    ax.grid(alpha=0.3)
    ax.legend(loc="center right", fontsize=9)
    ax.set_ylim(0, 36)
    savefig(fig, "fig3_防护前后导航误差.png")
    plt.close(fig)

    print()
    print("=== M5 电子反干扰完成 ===")
    print(f"图片输出目录：{_FIG_DIR}")

    # 保存关键指标供 M6 闭环汇总（唯一数据源，避免手工抄录不一致）
    import json
    print()
    print(">>> RL 自适应跳频稳态可用度（%d 个种子）：" % len(RL_SEEDS))
    for sd, v in zip(RL_SEEDS, rl_tail):
        print("    种子 %-3d : %.4f" % (sd, v))
    print("    均值 %.4f，最小 %.4f，最大 %.4f"
          % (rl_tail.mean(), rl_tail.min(), rl_tail.max()))

    metrics = {
        "module": "M5 特征支撑电子反干扰",
        "processing_gain_fhss_db": float(g_fhss),
        "processing_gain_dsss_db": float(g_dsss),
        "avail_baseline": float(avail_uniform[-2000:].mean()),
        "avail_rl_afh": float(rl_tail.mean()),
        "avail_rl_seeds": {int(sd): float(v) for sd, v in zip(RL_SEEDS, rl_tail)},
        "avail_rl_min": float(rl_tail.min()),
        "avail_rl_max": float(rl_tail.max()),
        "avail_rl_eps_bound": float((1 - 0.01) + 0.01 * (1 - n_jam / N_CH)),
        # 欺骗检测：蒙特卡洛检测实验（Pd=50% 与 AUC 都由统计量算出）
        "spoof_detect": {
            m: {"pd50_jsr_db": det[m]["pd50_jsr_db"],
                "auc": det[m]["auc"],
                "threshold": det[m]["threshold"]}
            for m in ("power", "correlation", "ins")},
        "spoof_detect_model": {k: (float(v) if not isinstance(v, str) else v)
                               for k, v in SPOOF_DETECT_MODEL.items()},
        "spoof_detect_n_mc": 20000,
        "ins_aided_max_error_m": float(
            navigation_error_vs_time(np.linspace(0, 20, 400), "ins").max()),
        "unprotected_max_error_m": float(
            navigation_error_vs_time(np.linspace(0, 20, 400), "none").max()),
    }
    with open(os.path.join(_MODULE_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[已保存] 指标 → {os.path.join(_MODULE_DIR, 'metrics.json')}")


if __name__ == "__main__":
    main()