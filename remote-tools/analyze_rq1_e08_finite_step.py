#!/usr/bin/env python3
"""Produce E08 tables and optional reproducible diagnostic plot."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

CLASSES = "ABCDU"
DIRS = ("addition", "removal")
STEP_X = [0,.01,.1,.25,.5,1.]
STEP_FIELDS = ["0.01","0.1","0.25","0.5","1.0"]


def safe_rank(x,y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(spearmanr(x,y).statistic)


def statistics_for(rows,tol,ntol):
    resolved=[r for r in rows if abs(r["curve"]["0.01"]-r["curve"]["-0.01"])>2*tol]
    endpoints=[r for r in rows if abs(r["curve"]["1.0"])>tol and abs(r["native_delta_nll"])>ntol]
    cls=Counter(r["classification"] for r in rows)
    return {"n":len(rows),"classes":{c:cls[c] for c in CLASSES},
        "positive_fd_resolved":sum(r["fd_slope"]>0 for r in resolved),
        "fd_resolved":len(resolved),
        "slope_spearman":safe_rank([r["predicted_slope"] for r in rows],[r["fd_slope"] for r in rows]),
        "median_fd_over_prediction":statistics.median(r["fd_slope"]/r["predicted_slope"] for r in rows),
        "median_endpoint_delta":statistics.median(r["curve"]["1.0"] for r in rows),
        "mean_endpoint_delta":statistics.mean(r["curve"]["1.0"] for r in rows),
        "mean_predicted_gain":statistics.mean(-r["predicted_slope"] for r in rows),
        "gain_realization":-sum(r["curve"]["1.0"] for r in rows)/sum(-r["predicted_slope"] for r in rows),
        "qgp_endpoint_gain_spearman":safe_rank([-r["predicted_slope"] for r in rows],[-r["curve"]["1.0"] for r in rows]),
        "abs_step_residual_spearman":safe_rank([abs(r["step"]) for r in rows],
                    [r["curve"]["1.0"]-r["predicted_slope"] for r in rows]),
        "native_t001_rounded_zero":sum(r["native_t001_zero"] for r in rows),
        "fp32_gains":sum(r["curve"]["1.0"] < -tol for r in rows),
        "fp32_harms":sum(r["curve"]["1.0"] > tol for r in rows),
        "fp16_gains":sum(r["native_delta_nll"] < -ntol for r in rows),
        "fp16_harms":sum(r["native_delta_nll"] > ntol for r in rows),
        "signs_same":sum(r["curve"]["1.0"] * r["native_delta_nll"] > 0 for r in endpoints),
        "signs_resolved":len(endpoints)}


def plot(rows,root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors=dict(zip(CLASSES,["#00786B","#2785CA","#B33929","#997502","#626975"]))
    fig,axes=plt.subplots(2,2,figsize=(10.8,7.4),sharex=True,sharey=True)
    for ax,(d,s) in zip(axes.flat,((d,s) for d in DIRS for s in ("low","high"))):
        selected=[r for r in rows if r["direction"]==d and r["scale_band"]==s]
        y=[]
        for r in selected:
            curve=[0.,*(r["curve"][t]*1e4 for t in STEP_FIELDS)]
            y.append(curve)
            ax.plot(STEP_X,curve,color=colors[r["classification"]],alpha=.55,lw=1.15,
                    marker="o",ms=2.3)
        ax.plot(STEP_X,np.median(np.asarray(y),axis=0),color="#101820",lw=2.15)
        ax.axhline(0,color="#66707B",lw=.75,ls=":")
        ax.set_title(f"{d.capitalize()} · {s} scale within rank band")
        ax.grid(axis="y",alpha=.18)
    for ax in axes[:,0]:
        ax.set_ylabel("ΔNLL (×10⁻⁴)")
    for ax in axes[-1]:
        ax.set_xlabel("Fraction of the deployed ternary step")
        ax.set_xticks([0,.1,.25,.5,1.])
    legend=[Line2D([],[],color=colors[c],label=c) for c in CLASSES if any(r["classification"]==c for r in rows)]
    legend.append(Line2D([],[],color="#101820",label="Median"))
    fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.5,.95),ncol=len(legend),frameon=False)
    fig.suptitle("E08 · Llama-2-7B + PT² · fit 17",fontsize=14,y=.995)
    fig.tight_layout(rect=(0,.0,1,.9))
    fig.savefig(root/"trajectories.png",dpi=180)
    fig.savefig(root/"trajectories.pdf")


def analyze(root,make_plot):
    d=json.loads((root/"analysis.json").read_text())
    m=json.loads((root/"sample_manifest.json").read_text())
    if d["status"]!="complete" or len(d["rows"])!=48 or d["grad_calls"]!=0 or m["reload"]["exact_deployed_hash_match_count"]!=224:
        raise RuntimeError("incomplete E08 or missing provenance")
    keys=("layer","proj","row","column","old","new","qgp","v0","v1")
    for a,b in zip(m["rows"],d["rows"],strict=True):
        if any(a[k]!=b[k] for k in keys):
            raise RuntimeError("frozen samples differ from measured rows")
    tol,ntol=d["tol_fp32"],d["tol_fp16"]
    rows=d["rows"]
    full={name:statistics_for([r for r in rows if r["direction"]==name],tol,ntol) for name in DIRS}
    cells={}
    for direction in DIRS:
        for rank in ("1-8","9-64","65-256"):
            for scale in ("low","high"):
                selected=[r for r in rows if (r["direction"],r["rank_band"],r["scale_band"])==(direction,rank,scale)]
                if len(selected)!=4:
                    raise RuntimeError("stratum size mismatch")
                cells[f"{direction}/{rank}/{scale}"]=statistics_for(selected,tol,ntol)
    (root/"summary.json").write_text(json.dumps({"by_direction":full,"cells":cells},indent=2,allow_nan=False))
    text=["# E08 单编辑有限步长可靠性","",
          "Llama-2-7B + PT²，fit 17 同一序列，48 个单坐标，零次反传。"
          f"FP32 容差 {tol:.2g} NLL，原生 FP16 容差 {ntol:.2g} NLL。"
          f"峰值已分配显存 {d['peak_alloc_gib']:.2f} GiB。","",
          "| 方向 | A | B | C | D | U | 可解析近零斜率中向上 | FP32 完整跳变有益/有害 | FP16 完整跳变有益/有害 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,r in full.items():
        classes=" | ".join(str(r["classes"][k]) for k in CLASSES)
        text.append(f"| {key} | {classes} | {r['positive_fd_resolved']}/{r['fd_resolved']} | "
                    f"{r['fp32_gains']}/{r['fp32_harms']} | {r['fp16_gains']}/{r['fp16_harms']} |")
    text += ["","A 为持续改善，B 为回升后仍有益，C 为先改善后翻转，D 为近端即升高，U 为无法稳健分类。"
             "未计入有益或有害的端点落在数值容差内。","",
             "| 方向 | 近零斜率秩相关 | 实测/预测斜率中位数 | QGP 与完整收益秩相关 | 步长与一阶残差秩相关 | 平均收益实现率 | FP32/FP16 端点同号 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key,r in full.items():
        def fmt(key):
            x=r[key]
            return "—" if x is None else f"{x:+.3f}"
        text.append(f"| {key} | {fmt('slope_spearman')} | {fmt('median_fd_over_prediction')} | "
                    f"{fmt('qgp_endpoint_gain_spearman')} | {fmt('abs_step_residual_spearman')} | "
                    f"{r['gain_realization']:+.1%} | {r['signs_same']}/{r['signs_resolved']} |")
    text += ["", "末步益处为 −ΔNLL，分层样本的收益实现率为平均实际收益除以平均预测收益。"
             "残差定义为实测完整 ΔNLL 减部署码字校正后的一阶斜率。",
             "", "### 分层端点","",
             "| 方向 / 排名 / 尺度 | FP32 有益/有害 | C | D | 平均 ΔNLL |",
             "|---|---:|---:|---:|---:|"]
    for key,r in cells.items():
        text.append(f"| {key} | {r['fp32_gains']}/{r['fp32_harms']} | {r['classes']['C']} | "
                    f"{r['classes']['D']} | {r['mean_endpoint_delta']:+.3e} |")
    text += ["", "### 同一组单编辑的组合","",
             "| 方向 | 实际坐标数 | 单编辑和 ΔNLL | 组合 ΔNLL | 非加性残差 | FP16 组合 ΔNLL |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in d["combos"]:
        text.append(f"| {r['direction']} | {r['total_coordinates']} | {r['sum_single_deltas']:+.3e} | "
                    f"{r['observed_delta']:+.3e} | {r['nonadditive_residual']:+.3e} | {r['native_delta_nll']:+.3e} |")
    text += ["", "| 原 B=8 每层 | 实际坐标数 | FP32 ΔNLL | FP16 ΔNLL |",
             "|---|---:|---:|---:|"]
    for key,r in d["bulk"].items():
        text.append(f"| {key} | {r['total_coordinates']} | {r['fp32_delta_nll']:+.5f} | {r['native_delta_nll']:+.5f} |")
    text += ["","完整 B=8 patch 的单编辑未全部测量，不能用小组合的残差归因 256 个坐标的变化。"
             "近零的 FP32 数值斜率与原 FP16 梯度比较属于诊断性证据。",
             "", "采样范围限于一个模型、一个窗口、正分候选与指定排名。"]
    (root/"analysis.md").write_text("\n".join(text)+"\n")
    if make_plot:
        plot(rows,root)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--plot",action="store_true")
    a=p.parse_args()
    analyze(a.root,a.plot)
