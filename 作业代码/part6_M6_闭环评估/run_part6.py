# -*- coding: utf-8 -*-
"""
run_part6.py
低空无人机信号特征 —— 第六部分（M6 特征价值闭环评估）主入口
====================================================================
汇总 M2–M5 的仿真指标，闭合「一套信号特征支撑对抗三线」的论证闭环：

    fig1_闭环总览图.png    信号特征为中心 → 三线辐射，标注各线关键指标
                           + 返回路径（三线结果反哺特征库 → 闭环）
    fig2_三线效能总表.png   一页总表：侦察 / 干扰 / 反干扰 的量化效能
    fig3_特征价值对比.png   三条线各自的「特征带来多少增益」柱状对比

数据来源
--------
**不手工抄录**，全部读取各模块运行后被自动写出的 metrics.json：
    part2_M2_信号特征分析/metrics.json
    part3_M3_电子侦察/metrics.json
    part4_M4_电子干扰/metrics.json
    part5_M5_电子反干扰/metrics.json
若某模块 metrics.json 缺失，对应指标显示为"—"并提示先行运行该模块。

用法：
    # 先分别运行 M2-M5，再运行本脚本
    python run_part6.py
依赖：numpy / matplotlib
"""

import json
import os
import sys

# 控制台编码兜底：中文 Windows 下 stdout 常为 GBK，若输出含 GBK 之外的字符
# （如 U+2212 减号），在 stdout 被重定向/管道时 Python 会抛 UnicodeEncodeError
# 而中断整个模块。这里先尝试切到 UTF-8，失败也不影响主流程。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
_FIG_DIR = os.path.join(_MODULE_DIR, "figures")
os.environ["MPLCONFIGDIR"] = os.path.join(_MODULE_DIR, ".mplcache")

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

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

_BASE = os.path.dirname(_MODULE_DIR)
MODULES = {
    "M2": os.path.join(_BASE, "part2_M2_信号特征分析"),
    "M3": os.path.join(_BASE, "part3_M3_电子侦察"),
    "M4": os.path.join(_BASE, "part4_M4_电子干扰"),
    "M5": os.path.join(_BASE, "part5_M5_电子反干扰"),
}


def load_metrics():
    """读取各模块 metrics.json，缺失则给出提示。"""
    out = {}
    for key, path in MODULES.items():
        fp = os.path.join(path, "metrics.json")
        if os.path.exists(fp):
            with open(fp, "r", encoding="utf-8") as f:
                out[key] = json.load(f)
        else:
            out[key] = None
            print(f"[提示] 未找到 {key} 的 metrics.json，请先运行该模块：{path}")
    return out


def savefig(fig, name, tight=True):
    os.makedirs(_FIG_DIR, exist_ok=True)
    path = os.path.join(_FIG_DIR, name)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[已保存] {path}")


def _g(m, *keys, default=None):
    """安全取值：_g(m, 'a', 'b') 等价 m['a']['b']。"""
    cur = m
    for k in keys:
        if cur is None:
            return default
        try:
            cur = cur[k] if not isinstance(k, int) else cur[k]
        except (KeyError, IndexError, TypeError):
            return default
        if cur is None:
            return default
    return cur


# ======================================================================
# 汇总表数据（从 metrics.json 提取，缺失则为 None）
# ======================================================================
def build_summary(met):
    m2, m3, m4, m5 = met.get("M2"), met.get("M3"), met.get("M4"), met.get("M5")

    rows = []

    # ---- 特征底座（M2） ----
    n_ex = _g(m2, 'n_features_extracted')
    n_pr = _g(m2, 'n_features_protocol')
    rows.append([
        "特征底座", "M2",
        "特征库组成",
        (f"提取特征 {n_ex} 维 + 体制参数 {n_pr} 维"
         if (n_ex is not None and n_pr is not None)
         else (f"{_g(m2,'n_signal_types')} 类信号 × {_g(m2,'n_features')} 维"
               if m2 else "—")),
        "提取特征由信号处理估计得到；体制参数为链路设计常数，不计入可分性",
    ])
    sep = _g(m2, "separability") or {}
    if sep:
        n_good = sep.get("n_dims_fisher_gt1")
        fisher_txt = (f"Fisher 比 >1 的维度 {n_good}/{n_ex}"
                      if n_good is not None else
                      f"最弱维 Fisher 比 {sep.get('min_fisher_ratio', float('nan')):.3g}")
        rows.append([
            "特征底座", "M2",
            "提取特征可分性",
            f"类间/类内散度迹比 {sep.get('trace_ratio', float('nan')):.1f}；"
            f"{fisher_txt}；"
            f"最近类心 {sep.get('nearest_centroid_acc', 0)*100:.1f}%",
            f"10 维提取特征，SNR={sep.get('snr_db', 0):.0f} dB，固定模板，样本内评价",
        ])
    rows.append([
        "特征底座", "M2",
        "跳频图案提取精度",
        (f"{_g(m2,'hop_extract_max_error_khz'):.1f} kHz"
         if m2 else "—"),
        (f"信道间隔 {_g(m2,'hop_channel_spacing_khz'):.1f} kHz，误差 < 1/12"
         if m2 else "—"),
    ])
    rows.append([
        "特征底座", "M2",
        "OFDM 调制域 EVM",
        (f"{_g(m2,'evm_clean_pct'):.2f}% (干净) / "
         f"{_g(m2,'evm_snr15_pct'):.2f}% (15dB)" if m2 else "—"),
        "观测底噪声下的调制质量特征",
    ])

    # ---- 电子侦察（M3） ----
    gain50 = _g(m3, "cfd_sensitivity_gain_pd50_db") if m3 else None
    gain10 = _g(m3, "cfd_sensitivity_gain_pd10_db") if m3 else None
    rows.append([
        "电子侦察", "M3",
        "弱信号检测灵敏度增益",
        (f"Pd=50% 判据：CFD 优于 ED {gain50:.1f} dB" if gain50 is not None else "—"),
        (f"固定窗功率，保守 ED； Pd≥10% 时增益 "
         f"{gain10:.1f} dB（ED 存在 SNR 墙 {_g(m3,'snr_wall_db'):.1f} dB）"
         if (gain10 is not None and m3) else "—"),
    ])
    cc = _g(m3, "cp_control") or {}
    if all(k in cc for k in ("cp", "random", "none")):
        rows.append([
            "电子侦察", "M3",
            "循环前缀结构对照实验",
            (f"CFD@-8dB：有 CP {cc['cp']['pd_cfd_at_-8db']*100:.1f}% vs "
             f"随机前缀 {cc['random']['pd_cfd_at_-8db']*100:.1f}% vs "
             f"无前缀 {cc['none']['pd_cfd_at_-8db']*100:.1f}%"),
            "移除复制关系后检出率接近名义虚警水平",
        ])
    check = _g(m3, "gaussian_check")
    if check:
        rows.append(["电子侦察","M3","复高斯对照 Pd=50%",
                     " / ".join(f"{check[k]['pd50']:.2f}" for k in ("known","conservative","cp")) + " dB",
                     "已知噪声 ED / 保守 ED / CP"])
    if _g(m3,"acc_indexed"):
        rows.append(["电子侦察","M3","输入消融 @-12dB",
                     f"抽点 {m3['acc_indexed']['-12']}% / 块均值 {m3['acc_cnn']['-12']}%",
                     "相同样本、初始化和训练顺序"])
    acc_rf = _g(m3, "acc_rf_multisnr") if m3 else None
    acc_cnn = _g(m3, "acc_cnn") if m3 else None
    rows.append([
        "电子侦察", "M3",
        "链路识别准确率 @-12dB",
        (f"手工特征+RF {acc_rf.get('-12', acc_rf.get(-12, '—'))}% / "
         f"CNN {acc_cnn.get('-12', acc_cnn.get(-12, '—'))}%"
         if (acc_rf and acc_cnn) else "—"),
        "六维特征与谱图，独立随机载荷",
    ])
    rows.append([
        "电子侦察", "M3",
        "单/多 SNR 训练对比 @-18dB",
        (f"多SNR {acc_rf.get('-18', acc_rf.get(-18,'—'))}% vs "
         f"单SNR {_g(m3,'acc_rf_singlesnr','-18', default=_g(m3,'acc_rf_singlesnr',-18))}%"
         if acc_rf else "—"),
        "训练范围与样本总量同时改变",
    ])

    # ---- 电子干扰（M4） ----
    rows.append([
        "电子干扰", "M4",
        "精准干扰增益",
        (f"{_g(m4,'precision_jamming_gain_db'):.1f} dB"
         if m4 else "—"),
        (f"跟随式 {_g(m4,'jsr_follow_db'):.1f} dB vs 宽带 "
         f"{_g(m4,'jsr_wideband_db'):.1f} dB 达 BER=1e-2" if m4 else "—"),
    ])
    rows.append([
        "电子干扰", "M4",
        "跳频处理增益（理论）",
        (f"{_g(m4,'fhss_channel_gain_db'):.1f} dB" if m4 else "—"),
        "带宽比仅作量级参照",
    ])

    # ---- 电子反干扰（M5） ----
    av_b = _g(m5, "avail_baseline") if m5 else None
    av_rl = _g(m5, "avail_rl_afh") if m5 else None
    av_lo = _g(m5, "avail_rl_min") if m5 else None
    av_hi = _g(m5, "avail_rl_max") if m5 else None
    rl_txt = "—"
    if av_rl is not None and av_b is not None:
        rl_txt = f"{av_rl*100:.2f}% vs 基线 {av_b*100:.1f}%"
        if av_lo is not None and av_hi is not None:
            rl_txt += f"（多种子 {av_lo*100:.1f}~{av_hi*100:.1f}%）"
    rows.append([
        "电子反干扰", "M5",
        "自适应跳频链路可用度",
        rl_txt,
        "RL（Q-learning）避让被干扰信道，5 个种子取均值",
    ])
    sd = _g(m5, "spoof_detect") or {}
    if all(k in sd for k in ("ins", "correlation", "power")):
        def _sgn(v):
            return (("-" if v < 0 else "+") if abs(v) > 0.05 else "") + f"{abs(v):.1f}"
        spoof_txt = (f"惯导 {_sgn(sd['ins']['pd50_jsr_db'])} dB / "
                     f"相关峰 {_sgn(sd['correlation']['pd50_jsr_db'])} dB / "
                     f"功率 {_sgn(sd['power']['pd50_jsr_db'])} dB")
        auc_txt = (f"AUC {sd['ins']['auc']:.2f} / {sd['correlation']['auc']:.2f} / "
                   f"{sd['power']['auc']:.2f}")
    else:
        spoof_txt = auc_txt = "—"
    rows.append([
        "电子反干扰", "M5",
        "欺骗检测灵敏度（Pd=50%）",
        spoof_txt,
        f"统计模型，H0 标定，{auc_txt}",
    ])
    rows.append([
        "电子反干扰", "M5",
        "抗欺骗定位误差",
        (f"无防护 {_g(m5,'unprotected_max_error_m'):.0f} m → "
         f"惯导辅助 {_g(m5,'ins_aided_max_error_m'):.1f} m" if m5 else "—"),
        "预设响应延时的独立定位情景",
    ])
    return rows


# ======================================================================
# fig1 闭环总览图
# ======================================================================
def draw_closed_loop(met):
    """闭环总览示意图。

    尺寸按「印刷宽 6.0 in」设计：图内字号 7.5–8.5pt，在报告里按 0.98\\textwidth
    插印时基本 1:1，文字可读；每个方框只放 3 行短文本，避免缩小后挤成一团。
    """
    m3, m4, m5 = met.get("M3"), met.get("M4"), met.get("M5")
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=7.5, tc="black", weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.5,rounding_size=1.4",
                                    fc=fc, ec=ec, lw=1.3, mutation_aspect=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=tc, weight=weight, linespacing=1.4)

    def arrow(x1, y1, x2, y2, color, lw=1.4, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle="-|>", mutation_scale=9,
                                     color=color, lw=lw, ls=ls,
                                     connectionstyle="arc3,rad=0.0"))

    # 中心：特征库
    box(29, 36, 42, 26,
        "低空无人机信号特征（特征库）\nFHSS · OFDM · GNSS\n时/频/时频/循环/调制域",
        "#F3EEFC", "#7C3AED", fs=8.0, tc="#5B21B6", weight="bold")

    # 三条线（每个框 3 行短文本）
    gain = _g(m3, "cfd_sensitivity_gain_pd50_db")
    acc_rf = _g(m3, "acc_rf_multisnr") or {}
    acc_cnn = _g(m3, "acc_cnn") or {}
    recog = acc_rf.get("-12", acc_rf.get(-12, "—"))
    cnnv = acc_cnn.get("-12", acc_cnn.get(-12, "—"))
    box(2, 70, 32, 24,
        "电子侦察（M3）\n"
        + (f"检测增益 {gain:.1f} dB（Pd=50%）\n" if gain is not None else "弱信号检测\n")
        + f"识别 −12 dB：{recog}% / {cnnv}%",
        "#E6F6F9", "#0E7490", fs=7.5, tc="#0B4A5A")

    g_jam = _g(m4, "precision_jamming_gain_db")
    box(66, 70, 32, 24,
        "电子干扰（M4）\n"
        + (f"精准干扰增益 {g_jam:.1f} dB\n" if g_jam is not None else "")
        + "GNSS：欺骗牵引 / 压制失锁",
        "#FDF1E7", "#C2410C", fs=7.5, tc="#7C2D12")

    av_b = _g(m5, "avail_baseline")
    av_rl = _g(m5, "avail_rl_afh")
    err_u = _g(m5, "unprotected_max_error_m")
    err_i = _g(m5, "ins_aided_max_error_m")
    anti = "电子反干扰（M5）\n"
    if av_rl is not None and av_b is not None:
        anti += f"可用度 {av_rl*100:.2f}%（基线 {av_b*100:.1f}%）\n"
    if err_u is not None and err_i is not None:
        anti += f"抗欺骗误差 {err_u:.0f} m → {err_i:.1f} m"
    box(29, 6, 42, 24, anti, "#EFF8E8", "#347A0E", fs=7.5, tc="#22510A")

    # 辐射箭头（特征 → 三线）
    arrow(40, 62, 19, 70, "#0E7490")
    arrow(60, 62, 81, 70, "#C2410C")
    arrow(50, 36, 50, 30, "#347A0E")
    ax.text(50, 97, "分任务仿真，分别核对输入与基线",
            ha="center", va="center", fontsize=7.5, color="#5B21B6")
    ax.text(50, 1.5, "定位误差为独立情景模型结果",
            ha="center", va="center", fontsize=7.5, color="#5B21B6", weight="bold")

    ax.set_title("低空无人机信号特征与对抗效能", fontsize=9, pad=4)
    savefig(fig, "fig1_闭环总览图.png", tight=False)
    plt.close(fig)


# ======================================================================
# fig2 三线效能总表（表格图）
# 说明：本图是报告表 8 的图片版，不嵌入报告（报告用 LaTeX 表格），
#       因此按较大的独立图片尺寸出图，便于单独查看/放进 PPT。
# ======================================================================
def draw_summary_table(rows):
    fig, ax = plt.subplots(figsize=(17.5, 7.4))
    ax.axis("off")
    col_labels = ["对抗线", "模块", "关键指标", "仿真结果", "说明"]
    cell_text = [[r[0], r[1], r[2], r[3], r[4]] for r in rows]

    tbl = ax.table(cellText=cell_text, colLabels=col_labels,
                   cellLoc="left", loc="center",
                   colWidths=[0.085, 0.045, 0.175, 0.345, 0.35])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.65)

    line_color = {"特征底座": "#7C3AED", "电子侦察": "#0E7490",
                  "电子干扰": "#C2410C", "电子反干扰": "#347A0E"}
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#D9E1EC")
        if r == 0:
            cell.set_facecolor("#EEF3F9")
            cell.set_text_props(weight="bold", color="#1B2430")
            cell.set_height(0.075)
        else:
            key = cell_text[r - 1][0]
            cell.set_facecolor("#FFFFFF" if r % 2 else "#F7F9FC")
            if c == 0:
                cell.set_text_props(weight="bold", color=line_color.get(key, "black"))
    ax.set_title("三线效能总表（数据取自各模块运行输出的 metrics.json，非手工抄录）",
                 fontsize=12.5, pad=14)
    savefig(fig, "fig2_三线效能总表.png")
    plt.close(fig)


# ======================================================================
# fig3 特征价值对比（柱状）
# ======================================================================
def draw_value_bars(met):
    """按量纲分面呈现 M3–M5 的条件化指标。"""
    m3, m4, m5 = met.get("M3"), met.get("M4"), met.get("M5")
    g = _g(m3, "cfd_sensitivity_gain_pd50_db")
    j = _g(m4, "precision_jamming_gain_db")
    av_b, av_rl = _g(m5, "avail_baseline"), _g(m5, "avail_rl_afh")
    err_u = _g(m5, "unprotected_max_error_m")
    err_i = _g(m5, "ins_aided_max_error_m")
    if any(v is None for v in (g, j, av_b, av_rl, err_u, err_i)):
        print("[提示] 缺少绘图指标，跳过特征价值图")
        return

    vals = [(g, j), ((av_rl - av_b) * 100,), (err_u / max(err_i, 1e-9),)]
    labels = [
        (["CFD 相对保守 ED\n所需 SNR 降低", "跟随式相对\n宽带干扰"], "检测与干扰（dB）", "dB"),
        (["自适应跳频\n可用度提升"], "跳频防护（百分点）", "百分点"),
        (["惯导辅助\n定位误差下降"], "导航防护（倍数）", "倍数"),
    ]
    colors = [["#1976A3", "#D14905"], ["#3B7F17"], ["#5B69A6"]]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), constrained_layout=True)
    for ax, vs, (cats, title, unit), cs in zip(axes, vals, labels, colors):
        bars = ax.bar(range(len(vs)), vs, color=cs, width=0.58)
        ax.set_xticks(range(len(cats)), cats, fontsize=9.5)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel("")  # 单位已包含在各分面标题中，避免窄分面间的纵轴标题拥挤
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(vs) * 1.26)
        for bar, value in zip(bars, vs):
            ax.text(bar.get_x() + bar.get_width()/2, value + max(vs)*0.025,
                    f"{value:.1f}", ha="center", va="bottom", fontsize=10)
    fig.suptitle("各实验条件下的量化效能", fontsize=11.5)
    savefig(fig, "fig3_特征价值对比.png", tight=False)
    plt.close(fig)


def main():
    print(">>> 读取各模块 metrics.json …")
    met = load_metrics()
    missing = [k for k, v in met.items() if v is None]
    if missing:
        print(f"[警告] 缺少指标：{missing}（对应指标将以 '—' 显示）")

    rows = build_summary(met)

    print("\n================= 三线效能总表（M6 闭环汇总） =================")
    for r in rows:
        print(f"  [{r[0]:<5}] {r[2]:<18} : {r[3]}")
    print("=============================================================")

    draw_closed_loop(met)
    draw_summary_table(rows)
    draw_value_bars(met)

    # 保存汇总表 CSV（与图一致的数据源）
    csv_path = os.path.join(_MODULE_DIR, "三线效能总表.csv")
    with open(csv_path, "w", encoding="utf-8-sig") as f:
        f.write("对抗线,模块,关键指标,仿真结果,说明\n")
        for r in rows:
            f.write(",".join(str(x).replace(",", "，") for x in r) + "\n")
    print(f"\n[已保存] 总表 CSV → {csv_path}")
    print("=== M6 特征价值闭环评估完成 ===")
    print(f"图片输出目录：{_FIG_DIR}")


if __name__ == "__main__":
    main()