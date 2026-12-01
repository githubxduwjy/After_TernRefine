#!/usr/bin/env python3
"""Verify saved E09 results and render tables from the frozen selection."""
import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

METHODS = {
    "a_apg": "A / 首次不改善停止",
    "a_multi": "A / 四前缀择优",
    "b_uniform": "B / Uniform",
    "b_global": "B / Global",
    "b_capped": "B / Capped Global",
    "c_staged": "C / 分阶段组合",
}
METRICS = ("fit", "selection", "w2", "c4")
BUDGETS = (32, 64, 128, 256)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_key(q0, actions):
    return hashlib.sha256(json.dumps([q0, sorted(a[:6] for a in actions)]).encode()).hexdigest()


def delta(value):
    return f"{value:+.6f}" if value else "0"


def signed(values):
    return " / ".join(delta(x) for x in values)


def pp(value):
    return f"{value:+.2f}" if value else "0.00"


def ratio(value):
    return f"{value:+.1%}" if value is not None else "—"


def verify(root, decisions, result):
    if (read(root / "exit_code") != 0 or result["status"] != "complete"
            or result["language"] != read(root / "language.json")
            or result["language"]["decision_sha256"] != sha(root / "frozen_decisions.json")
            or result["q0_sha256"] != decisions["q0_sha256"] or result["new_backward_calls"] != 0
            or result["restored_selection_nll"] != decisions["selection_nll_q0"]
            or sha(root / "EXPERIMENT_PLAN_E09_20261127.md") != decisions["protocol_sha256"]
            or sha(root / "cegsp_rq1_e09_projection_llama.py") != decisions["runner_sha256"]):
        raise ValueError("incomplete or inconsistent E09 result")
    q0 = result["q0_sha256"]
    base = decisions["q0_state"]
    states = decisions["states"]
    fits = decisions["fits"]
    if list(fits) != ["0", "17", "33"] or set(result["language"]["per_fit"]) != set(fits):
        raise ValueError("incorrect fit IDs")
    windows = decisions["eval_window_sha256"]
    all_hashes = [s["fit_sha256"] for s in decisions["sources"].values()] + [h for ids in windows.values() for h in ids]
    if ({name: len(ids) for name, ids in windows.items()} != {"selection": 2, "w2": 32, "c4": 32}
            or len(set(all_hashes)) != len(all_hashes)):
        raise ValueError("unexpected data split manifests")
    for tag, state in states.items():
        actions = state["actions"]
        counts = Counter(str(a[0]) for a in actions)
        groups = Counter((a[0], a[1], a[2], a[3] // 128) for a in actions)
        if (state_key(q0, actions) != tag or len({tuple(a[:4]) for a in actions}) != len(actions)
                or len(actions) != state["changed"] or counts != state["layer_counts"]
                or max(groups.values(), default=0) > 2
                or not math.isclose(state["predicted_gain"], math.fsum(a[6] for a in actions), rel_tol=1e-12)
                or state["additions"] != sum(a[4] == 0 for a in actions)
                or state["removals"] != sum(a[5] == 0 for a in actions)):
            raise ValueError("invalid state or state identity")
    for fit, record in fits.items():
        zero = decisions["selection_nll_q0"]
        state_losses = record["state_selection_nll"]
        if decisions["sources"][fit]["profile"]["backward_calls"] != 1 or state_losses[base] != zero:
            raise ValueError("source cost or Q0 selection differs")
        for mode in ("a_free", "a_removal"):
            a = record[mode]
            curve = a["curve"]
            parent = set()
            for prefix, point in zip(BUDGETS, curve, strict=True):
                state = states[point["state"]]
                coords = {tuple(x[:6]) for x in state["actions"]}
                if (not parent < coords or state["changed"] != prefix or
                        set(state["layer_counts"].values()) != {prefix // 32}
                        or len(state["layer_counts"]) != 32 or point["candidate_forwards"] != 2):
                    raise ValueError("non-nested or non-uniform A prefix")
                parent = coords
            prefixes = [base] + [p["state"] for p in curve]
            apg = base
            num = 0
            for state in prefixes[1:]:
                num += 1
                if state_losses[state] >= state_losses[apg]:
                    break
                apg = state
            if (apg != a["apg"] or num != a["apg_candidate_tests"]
                    or min(prefixes, key=state_losses.__getitem__) != a["best"]
                    or a["multi_scale_candidate_tests"] != 4):
                raise ValueError("A decision differs from registered policy")
        b = record["b"]
        if (b["uniform"]["state"] != record["a_free"]["curve"][2]["state"]
                or any(states[p["state"]]["changed"] != 128 for p in b.values())
                or max(states[b["capped_global"]["state"]]["layer_counts"].values()) > 8):
            raise ValueError("B budget alignment failed")
        c = record["c"]
        parent = base
        old_full = set()
        for point, trial in zip(record["a_free"]["curve"], c["trials"], strict=True):
            full = {tuple(x) for x in states[point["state"]]["actions"]}
            chunk = {tuple(x) for x in trial["chunk_actions"]}
            sp = states[trial["state"]]["actions"]
            expected = {tuple(x) for x in states[parent]["actions"]} | chunk
            conditional_gain = state_losses[parent] - state_losses[trial["state"]]
            if (full - old_full != chunk or {tuple(x) for x in sp} != expected
                    or trial["parent_state"] != parent or trial["candidate_forwards"] != 2
                    or trial["conditional_gain"] != conditional_gain
                    or trial["accepted"] != (conditional_gain > 0)):
                raise ValueError("C proposal does not reproduce from frozen state")
            old_full = full
            if trial["accepted"]:
                parent = trial["state"]
        if c["candidate_tests"] != 4 or c["selected"] != parent:
            raise ValueError("unexpected C selection cost or state")
        language = result["language"]["per_fit"][fit]["states"]
        nll0 = result["language"]["per_fit"][fit]["fit_q0_nll"]
        if language.keys() != state_losses.keys():
            raise ValueError("missing candidate measurements")
        for tag, row in language.items():
            predicted = states[tag]["predicted_gain"]
            if (row["fit_delta"] != row["fit_nll"] - nll0
                    or row["selection_delta"] != state_losses[tag] - zero
                    or row["fit_gain_realization"] != (-row["fit_delta"] / predicted if predicted else None)
                    or any(v - result["language"]["q0_holdout"][k] != row["heldout_delta"][k]
                           for k, v in row["heldout_nll"].items())):
                raise ValueError("reported delta or realization differs from its source")
    downstream = result["downstream"]
    filenames = {base: ("q0_samples.jsonl.gz", downstream["q0_samples_sha256"])}
    filenames.update({tag: (m["file"], m["samples_sha256"]) for tag, m in downstream["state_files"].items()})
    expected = {tag for f in fits.values() for tag in f["methods"].values()} | {base}
    if filenames.keys() != expected:
        raise ValueError("unmatched downstream models")
    samples = {}
    for tag, (name, digest) in filenames.items():
        path = root / name
        if sha(path) != digest:
            raise ValueError("downstream sample checksum mismatch")
        scores = {key: {} for key in downstream["counts"]}
        with gzip.open(path, "rt") as file:
            for line in file:
                task, doc, value = json.loads(line)
                if doc in scores[task] or value not in (0, 1):
                    raise ValueError("invalid downstream sample")
                scores[task][doc] = value
        if any(len(doc) != downstream["counts"][task] or
               (tag != base and doc.keys() != samples[base][task].keys()) for task, doc in scores.items()):
            raise ValueError("unmatched sample IDs")
        samples[tag] = scores

    def verify_contrast(left, right, measured):
        per_task = {}
        per_fit = dict.fromkeys(fits, 0)
        for t in downstream["counts"]:
            differences = []
            for fit, record in fits.items():
                a = samples[record["methods"][left]][t]
                b = samples[record["methods"][right]][t] if right else samples[base][t]
                d = mean(v - b[k] for k, v in a.items()) * 100
                per_fit[fit] += d / len(downstream["counts"])
                differences.append(d)
            per_task[t] = mean(differences)
            if abs(measured["per_task_delta_pp"][t] - per_task[t]) > 1e-8:
                raise ValueError("downstream task accuracy differs from raw scores")
        if abs(measured["macro_delta_pp"] - mean(per_task.values())) > 1e-8 or any(
                abs(v - saved) > 1e-8 for v, saved in zip(per_fit.values(), measured["per_fit_macro_delta_pp"], strict=True)):
            raise ValueError("downstream macro differs from raw scores")
    for name, measured in downstream["versus_q0"].items():
        verify_contrast(name, None, measured)
    for tag, measured in downstream["direct"].items():
        verify_contrast(*tag.split("_vs_"), measured)


def tables(d, result):
    fits, states = d["fits"], d["states"]
    lang = {idx: m["states"] for idx, m in result["language"]["per_fit"].items()}

    def collect(tags):
        return [lang[idx][tag] for idx, tag in tags.items()]

    def metric(row, name):
        if name in ("fit", "selection"):
            return row[name + "_delta"]
        return row["heldout_delta"][name]

    def summary(rows):
        return [mean(metric(row, m) for row in rows) for m in METRICS]

    def failure(rows):
        return [sum(metric(row, m) > 0 for row in rows) for m in METRICS]

    def efficiency(tags, rows):
        qgp = sum(states[tag]["predicted_gain"] for tag in tags.values())
        return sum(-row["fit_delta"] for row in rows) / qgp if qgp else None

    yield "## E09-A 前缀与停止规则"
    yield ""
    yield "| 候选空间 | Fit | Q0 → 32 → 64 → 128 → 256 的选择 ΔNLL | APG 编辑数（验证次数） | 四前缀择优编辑数 |"
    yield "|---|---:|---|---:|---:|"
    for key, name in (("a_free", "Free"), ("a_removal", "Removal-only")):
        for i, values in fits.items():
            rec = values[key]
            selection = signed([0] + [p["selection_delta"] for p in rec["curve"]])
            yield f"| {name} | {i} | {selection} | {states[rec['apg']]['changed']}（{rec['apg_candidate_tests']}） | {states[rec['best']]['changed']} |"
    yield ""
    yield "| Free 固定编辑数 | 平均拟合 ΔNLL | 平均选择 ΔNLL | 平均 W2 ΔNLL | 平均 C4 ΔNLL | 加权收益实现率 | 退化窗数 Fit/选择/W2/C4 |"
    yield "|---:|---:|---:|---:|---:|---:|---|"
    for j, budget in enumerate(BUDGETS):
        tags = {i: f["a_free"]["curve"][j]["state"] for i, f in fits.items()}
        rows = collect(tags)
        row = " | ".join(delta(v) for v in summary(rows))
        failures = "/".join(str(n) for n in failure(rows))
        yield f"| {budget} | {row} | {ratio(efficiency(tags, rows))} | {failures} |"
    yield ""
    yield "| Fit 17 Removal-only（全模型编辑数） | 32 | 64 | 128 | 256 |"
    yield "|---|---:|---:|---:|---:|"
    fit17 = fits["17"]["a_removal"]["curve"]
    for key, text in (("fit_delta", "原生拟合 ΔNLL"), ("selection_delta", "独立选择 ΔNLL")):
        values = [delta(lang["17"][p["state"]][key]) for p in fit17]
        yield f"| {text} | {' | '.join(values)} |"
    yield ""

    yield "## E09-B 层级分配"
    yield ""
    yield "| Fit | 128 编辑分配 | 覆盖层数 | 单层最大数 | 加 / 删 | QGP 总和 | 拟合 ΔNLL | 选择 ΔNLL | 收益实现率 |"
    yield "|---:|---|---:|---:|---:|---:|---:|---:|---:|"
    for i, fit in fits.items():
        for name in ("b_uniform", "b_global", "b_capped"):
            tag = fit["methods"][name]
            st, m = states[tag], lang[i][tag]
            yield (f"| {i} | {METHODS[name].split(' / ')[1]} | {len(st['layer_counts'])} | {max(st['layer_counts'].values())} "
                   f"| {st['additions']} / {st['removals']} | {st['predicted_gain']:.6f} "
                   f"| {delta(m['fit_delta'])} | {delta(m['selection_delta'])} | {ratio(m['fit_gain_realization'])} |")
    yield ""

    yield "## E09-C 分阶段组合"
    yield ""
    yield "| Fit | 四批状态（按顺序） | 四批条件收益 | A 最终编辑数 | C 最终编辑数 | C − A 选择 ΔNLL | C − A W2 ΔNLL | C − A C4 ΔNLL |"
    yield "|---:|---|---|---:|---:|---:|---:|---:|"
    for i, fit in fits.items():
        steps = fit["c"]["trials"]
        accepted = " / ".join("接受" if p["accepted"] else "拒绝" for p in steps)
        gains = signed([p["conditional_gain"] for p in steps])
        a, c = (fit["methods"][m] for m in ("a_multi", "c_staged"))
        diffs = " | ".join(delta(metric(lang[i][c], key) - metric(lang[i][a], key)) for key in METRICS[1:])
        yield f"| {i} | {accepted} | {gains} | {states[a]['changed']} | {states[c]['changed']} | {diffs} |"
    yield ""

    yield "## 语言建模与下游结果"
    yield ""
    yield "| 方法 | 编辑数（0 / 17 / 33） | 平均拟合 ΔNLL | 平均选择 ΔNLL | 平均 W2 ΔNLL | 平均 C4 ΔNLL | 退化窗数 Fit/选择/W2/C4 | 回退窗数 | 加权收益实现率 |"
    yield "|---|---|---:|---:|---:|---:|---|---:|---:|"
    for name, label in METHODS.items():
        tags = {i: f["methods"][name] for i, f in fits.items()}
        rows = collect(tags)
        avg = " | ".join(delta(v) for v in summary(rows))
        failures = "/".join(str(n) for n in failure(rows))
        budgets = [states[tag]["changed"] for tag in tags.values()]
        yield f"| {label} | {' / '.join(map(str, budgets))} | {avg} | {failures} | {budgets.count(0)} | {ratio(efficiency(tags, rows))} |"
    yield ""
    yield "| 方法 / 直接对照 | PIQA Δpp | ARC-Easy Δpp | 宏平均 Δpp［95% 区间］ | 按拟合窗 Δpp |"
    yield "|---|---:|---:|---:|---|"
    downstream = result["downstream"]
    for name, row in {**downstream["versus_q0"], **downstream["direct"]}.items():
        label = METHODS.get(name)
        if label is None:
            left, right = name.split("_vs_")
            label = f"{METHODS[left]} − {METHODS[right]}"
        ci = ", ".join(pp(v) for v in row["macro_ci_pp"])
        per_fit = " / ".join(pp(v) for v in row["per_fit_macro_delta_pp"])
        yield (f"| {label} | {pp(row['per_task_delta_pp']['piqa'])} | {pp(row['per_task_delta_pp']['arc_easy'])} "
               f"| {pp(row['macro_delta_pp'])} ［{ci}］ | {per_fit} |")
    yield ""
    yield "## 投影与验证成本"
    yield ""
    yield "| Fit | 缓存候选构建 / s | APG 回放 / s | A 四前缀 / s | C 四阶段 / s | 验证峰值 allocated / GiB | reserved / GiB | 缓存来源反传 / s |"
    yield "|---:|---:|---:|---:|---:|---:|---:|---:|"
    for i, f in fits.items():
        p, old = f["projection_profile"], d["sources"][i]["profile"]
        yield (f"| {i} | {p['build_seconds']:.2f} | {f['a_free']['apg_seconds']:.2f} | {f['a_free']['multi_scale_seconds']:.2f} "
               f"| {f['c']['seconds']:.2f} | {p['peak_allocated_gib']:.2f} | {p['peak_reserved_gib']:.2f} | {old['calibration_seconds']:.2f} |")
    yield ""
    old_profiles = [record["profile"] for record in d["sources"].values()]
    pool = [p["pool_seconds"] for p in old_profiles]
    old_peak = max(p["peak_allocated_gib"] for p in old_profiles)
    yield (f"原始一次反传的 allocated 峰值最高 {old_peak:.2f} GiB，缓存生成 {min(pool):.2f}–{max(pool):.2f} s。"
           "本轮直接加载这些候选。A 和 C 各四次候选验证，每次两段文本，共八次序列前向。")
    yield ""
    yield (f"全程 {result['total_seconds']:.1f} s，拟合与 W2/C4 评价 {result['language']['seconds']:.1f} s，"
           f"下游评价 {downstream['seconds']:.1f} s。共从冻结状态完成 {len(downstream['state_files'])} 个独立非零编辑模型的逐例评价，"
           "各方法共享对应的已验证状态。候选峰值为同一拟合窗口中所有政策验证期间的记录。")


def plot(decisions, result, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures, axes = plt.subplots(1, 3, figsize=(12.6, 3.45), layout="constrained")
    colors = ("#2C6DA4", "#C87039", "#398060")
    markers = ("o", "s", "^")
    fits = decisions["fits"]
    language = result["language"]["per_fit"]
    x = range(5)
    for ax in axes:
        ax.axhline(0, color="#626B72", lw=0.8)
        ax.grid(axis="y", color="#E2E6EA", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    for ax in axes[:2]:
        ax.set_xticks(x, ("0", "32", "64", "128", "256"))
        ax.set_xlabel("Weight edits (whole model)")
        ax.set_ylabel("ΔNLL vs. Q0")
    axes[0].set_title("(a) Free-occupancy prefixes", loc="left")
    for (fit, row), color, marker in zip(fits.items(), colors, markers, strict=True):
        curve = row["a_free"]["curve"]
        axes[0].plot(x, [0] + [p["selection_delta"] for p in curve], color=color,
                     marker=marker, label=f"Fit {fit}")
    axes[0].legend(frameon=False, loc="upper left")
    axes[1].set_title("(b) Removal-only, fit 17", loc="left")
    endpoints = fits["17"]["a_removal"]["curve"]
    for key, name, color, marker in zip(("fit", "selection"), ("Fit text", "Selection text"), colors[:2], markers[:2], strict=True):
        change = [language["17"]["states"][p["state"]][key + "_delta"] for p in endpoints]
        axes[1].plot(x, [0] + change, color=color, marker=marker, label=name)
    axes[1].legend(frameon=False, loc="upper left")
    axes[2].set_title("(c) Staged minus four-prefix", loc="left")
    axes[2].set_ylabel("NLL difference (C − A)")
    axes[2].set_xticks(range(4), ("Fit", "Selection", "W2", "C4"))
    for j, ((fit, row), color) in enumerate(zip(fits.items(), colors, strict=True)):
        a, c = (language[fit]["states"][row["methods"][key]] for key in ("a_multi", "c_staged"))
        changes = [c[k + "_delta"] - a[k + "_delta"] for k in METRICS[:2]]
        changes.extend(c["heldout_delta"][k] - a["heldout_delta"][k] for k in METRICS[2:])
        xs = [k + (j - 1) * 0.23 for k in range(4)]
        axes[2].bar(xs, changes, width=0.20, color=color, label=f"Fit {fit}")
        for xbar, value in zip(xs, changes):
            if value == 0:
                axes[2].plot(xbar, 0, "_", color=color, markersize=8)
    axes[2].legend(frameon=False, fontsize=8, loc="best")
    figures.savefig(stem.with_suffix(".pdf"))
    figures.savefig(stem.with_suffix(".png"), dpi=220)
    plt.close(figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    decisions = read(args.root / "frozen_decisions.json")
    result = read(args.root / "analysis.json")
    verify(args.root, decisions, result)
    report = "\n".join(tables(decisions, result)) + "\n"
    if args.out:
        args.out.write_text(report)
    else:
        print(report, end="")
    if args.plot:
        plot(decisions, result, args.plot)


if __name__ == "__main__":
    main()
