#!/usr/bin/env python3
"""Summarize finite interaction results and the registered continuation gates."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from cegsp_rq1_e02_downstream_opt350m import write_json

TYPES = ("same_AD","same_AA","same_DD","cross_group_AD","cross_layer_AD")


def corr(x, y):
    if len(x) < 3 or min(np.ptp(x), np.ptp(y)) == 0:
        return None
    return float(spearmanr(x,y).statistic)


def report(path):
    a = json.loads((path/"analysis.json").read_text())
    rows = a["pairs"]
    if a["status"] != "complete" or len(rows) != 40 or a["backward_calls"] != 0:
        raise RuntimeError("incomplete finite edit run")
    extra = {}
    document = ["# E07-A 有限编辑交互诊断", "",
                f"共 40 对、{a['distinct_edited_states']} 个不同编辑状态，零次反传。"
                f"用 {a['device']} FP32 计算，FP64 累积。Q0 前后重复评估。"
                f"交互判断容差为 {a['interaction_tolerance']:.1e} NLL。", "",
                "| 数据 | C 与实际交互 I 的 Spearman | 单编辑对角扰动与单编辑残差 | 双单编辑有益 | 双单编辑有益但组合有害 |",
                "|---|---:|---:|---:|---:|"]
    def fmt(v):
        return "—" if v is None else f"{v:+.3f}"
    for split in ("fit","selection"):
        samples = {}
        for r in rows:
            for j,key in enumerate(("a","b")):
                x = r[key]
                v = (r[f"{split}_diag"][j],r[split][f"delta_{key}"]+x[6])
                before = samples.setdefault(tuple(x[:4]),v)
                if abs(before[0]-v[0]) > 1e-12 or abs(before[1]-v[1]) > 1e-12:
                    raise RuntimeError("repeated coordinate differs among proposals")
        rho = corr(*zip(*samples.values()))
        extra[split] = {"n_singles":len(samples),"rho_single_diagonal_residual":rho}
        meta = a["summary"][split]
        document.append(f"| {split} | {fmt(meta['rho_C_I'])} | {fmt(rho)} | "
                        f"{meta['both_singles_help']}/40 | {meta['both_singles_help_combo_hurts']}/40 |")
    document += ["", "| 类型 | Fit ρ(C,I) | Selection ρ(C,I) | Fit median I | Selection median I |",
                 "|---|---:|---:|---:|---:|"]
    for ty in TYPES:
        vals = [a["summary"][s] for s in ("fit","selection")]
        med = [np.median(r["I_by_type"][ty]) for r in vals]
        document.append(f"| {ty} | {fmt(vals[0]['rho_C_I_by_type'].get(ty))} | {fmt(vals[1]['rho_C_I_by_type'].get(ty))} | "
                        f"{med[0]:+.2e} | {med[1]:+.2e} |")
    diag = all((v["rho_single_diagonal_residual"] or 0) >= .30 for v in extra.values())
    document += ["", f"AADR-I 推进门槛：{'通过' if a['AADR_I_gate'] else '未通过'}。"
                 f"AADR-D 推进门槛：{'通过' if diag else '未通过'}。", "",
                 "C 只在同一模块同输出行定义。每类型 8 对，属于单模型单窗口、匹配有限的机制筛查。"]
    write_json(path/"gates.json",{"AADR_I_gate":a["AADR_I_gate"],"AADR_D_gate":diag,"single_edit":extra})
    (path/"analysis.md").write_text("\n".join(document)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    report(p.parse_args().path)
