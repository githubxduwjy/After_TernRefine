#!/usr/bin/env python3
"""Reconstruct E10 selections and report paired endpoint comparisons."""
import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from analyze_rq1_e09_projection import read, sha, state_key, delta, pp, ratio

FITS = ("0", "17", "33")
SPACES = ("addition", "removal", "free", "cpsr")
POLICIES = ("prefix", "sdc", "x")
METRICS = ("fit", "selection", "w2", "c4")
NAMES = {
    "a_apg": "APG",
    "a_prefix4": "四前缀",
    "a_sdc": "SDC",
    "a_prefix5": "五前缀",
    "a_sdc5": "SDC-5Block",
    "a_x": "SDC-X",
    "b_progressive": "Progressive",
    "b_uniform": "Uniform",
    "b_interleaved": "Interleaved",
}
SPATIAL = {"addition": "Addition", "removal": "Removal", "free": "Free", "cpsr": "CPSR"}
SELECTOR = {"prefix": "四前缀", "sdc": "SDC", "x": "SDC-X"}
PLANS = {
    "a_sdc": ((0,), (1,), (2, 3), (4, 5, 6, 7)),
    "a_sdc5": ((0,), (1,), (2,), (3,), (4, 5, 6, 7)),
    "b_uniform": ((0, 1), (2, 3), (4, 5), (6, 7)),
    "b_interleaved": ((0, 4), (1, 5), (2, 6), (3, 7)),
}
PLANS["a_x"] = PLANS["b_progressive"] = PLANS["a_sdc"]


def name(key):
    if key in NAMES:
        return NAMES[key]
    _, space, policy = key.split("_")
    return f"{SPATIAL[space]} / {SELECTOR[policy]}"


def assert_stage(q0, base, scores, record, pool, plan, exchange_allowed):
    accepted, exchange = (), record["exchange"]

    def tag(ids):
        return state_key(q0, [a[i] for group in ids for a in pool.values() for i in plan[group]])

    tried = None
    for idx, step in enumerate(record["stages"]):
        candidate = tag(accepted + (idx,))
        before = tag(accepted)
        current, proposal = scores[before], scores[candidate]
        if (step["block"] != idx or tuple(step["before"]) != accepted
                or step["proposal"]["tag"] != candidate or step["proposal"]["nll"] != proposal
                or step["conditional_gain"] != current - proposal):
            raise ValueError("staged replay proposal does not match")
        decision = "skip"
        if proposal < current:
            accepted += (idx,)
            decision = "accept"
        elif exchange_allowed and accepted and tried is None:
            h = accepted[:-1]
            hb = tag(h + (idx,))
            original = scores[tag(h)]
            alternative = scores[hb]
            if exchange is None:
                raise ValueError("registered exchange trigger missing")
            expected = {"dropped_block": accepted[-1], "incoming_block": idx, "H": tag(h), "HA": before,
                        "HB": hb, "HAB": candidate, "loss_H": original, "loss_HA": current,
                        "loss_HB": alternative, "loss_HAB": proposal,
                        "interaction": proposal - current - alternative + original,
                        "replacement_gain": current - alternative, "accepted": alternative < current}
            if any(exchange[key] != v for key, v in expected.items()) or exchange["test"]["tag"] != hb:
                raise ValueError("recorded exchange losses do not match replay")
            tried = idx
            if alternative < current:
                accepted = h + (idx,)
                decision = "exchange"
        if tuple(step["after"]) != accepted or step["decision"] != decision:
            raise ValueError("staged replay decision does not match")
    if (len(record["stages"]) != len(plan) or record["validations"] != len(plan) + int(tried is not None)
            or (exchange is None) != (tried is None) or record["selected"] != tag(accepted) or tag(()) != base):
        raise ValueError("invalid staged endpoint or evaluation count")


def verify(root, decisions, result):
    if (result["status"] != "complete" or read(root / "exit_code") != 0
            or sha(root / "frozen_decisions.json") != result["frozen_sha256"]
            or result["language"] != read(root / "language.json")
            or result["new_backward_calls"] != 0 or decisions["new_backward_calls"] != 0):
        raise ValueError("incomplete E10 artifact")
    for key, filename in (("script_sha256", "cegsp_rq1_e10_sdc.py"),
                          ("state_book_sha256", "cegsp_rq1_e09_projection_llama.py"),
                          ("protocol_sha256", "EXPERIMENT_PLAN_E10_20261127.md")):
        if decisions[key] != sha(root.parent / filename) or result[key] != decisions[key]:
            raise ValueError("E10 source provenance mismatch")
    q0, base = decisions["q0"], decisions["base"]
    states, fits = decisions["states"], decisions["fits"]
    if tuple(fits) != FITS or tuple(result["language"]["fits"]) != FITS:
        raise ValueError("unexpected fit IDs")
    for tag, state in states.items():
        actions = state["actions"]
        coords = {tuple(a[:4]) for a in actions}
        groups = Counter((a[0], a[1], a[2], a[3] // 128) for a in actions)
        if (state_key(q0, actions) != tag or len(actions) != len(coords) or state["changed"] != len(coords)
                or max(groups.values(), default=0) > 2 or state["additions"] != sum(a[4] == 0 for a in actions)
                or max(state["layer_counts"].values(), default=0) > 8):
            raise ValueError("invalid frozen state")
    for i, f in fits.items():
        losses = f["selection_nll"]
        zero = decisions["selection_q0"]
        if losses[base] != zero or set(losses) != set(f["predicted"]):
            raise ValueError("selection accounting mismatch")
        for space in SPACES:
            pool = f["pools"][space]
            if len(pool) != (32 if result["model"] == "llama" else 24) or any(len(v) != 8 for v in pool.values()):
                raise ValueError("incorrect pool budget")
            if f["fixed8"][space] != state_key(q0, [a for v in pool.values() for a in v]):
                raise ValueError("fixed budget does not match pool")
            if space == "cpsr":
                for a in pool.values():
                    for x, y in zip(a[::2], a[1::2], strict=True):
                        if x[:3] != y[:3] or x[3] // 128 != y[3] // 128 or x[4] != 0 or y[5] != 0:
                            raise ValueError("CPSR pool does not contain indivisible pairs")
        for key, policy in f["policies"].items():
            if key == "a_apg":
                p4 = f["policies"]["a_prefix4"]
                accepted, tests = base, 0
                for p in p4["points"]:
                    tests += 1
                    if p["nll"] >= losses[accepted]:
                        break
                    accepted = p["tag"]
                if (policy["selected"], policy["validations"]) != (accepted, tests):
                    raise ValueError("APG differs from first-stop replay")
                continue
            space = key.split("_")[1] if key.startswith("c_") else "free"
            pool = f["pools"][space]
            if "points" in policy:
                sizes = {"a_prefix4": (1, 2, 4, 8), "a_prefix5": (1, 2, 3, 4, 8)}.get(key, (2, 4, 6, 8))
                tags = [state_key(q0, [a for row in pool.values() for a in row[:size]]) for size in sizes]
                if ([p["tag"] for p in policy["points"]] != tags
                        or policy["selected"] != min([base] + tags, key=losses.__getitem__)
                        or policy["validations"] != len(sizes)):
                    raise ValueError("static selection differs from registered grid")
            else:
                assert_stage(q0, base, losses, policy, pool,
                             PLANS.get(key, PLANS["b_uniform"]), key.endswith("_x"))
        language = result["language"]["fits"][i]["rows"]
        if set(language) != set(losses):
            raise ValueError("incomplete fit or selection results")
        for tag, row in language.items():
            pred = f["predicted"][tag]
            if (row["selection_delta"] != losses[tag] - zero or
                    row["fit_gain_realization"] != (-row["fit_delta"] / pred if pred else None)):
                raise ValueError("frozen score or gain realization differs")
    verify_downstream(root, decisions, result["downstream"])


def verify_downstream(root, frozen, result):
    fits, base = frozen["fits"], frozen["base"]
    states = {p["selected"] for f in fits.values() for p in f["policies"].values()} | {base}
    if set(result["states"]) != states or result["sample_counts"] != {"piqa": 1838, "arc_easy": 2376}:
        raise ValueError("downstream coverage incomplete")
    samples = {}
    for tag, record in result["states"].items():
        path = root / record["filename"]
        if sha(path) != record["samples_sha256"]:
            raise ValueError("downstream sample state checksum mismatch")
        by_task = {key: {} for key in result["sample_counts"]}
        with gzip.open(path, "rt") as file:
            for line in file:
                t, k, v = json.loads(line)
                if k in by_task[t] or v not in (0, 1):
                    raise ValueError("invalid or repeated score")
                by_task[t][k] = v
        if any(len(rows) != result["sample_counts"][t] for t, rows in by_task.items()):
            raise ValueError("downstream sample count mismatch")
        samples[tag] = by_task
    if any(set(sample[t]) != set(samples[base][t]) for sample in samples.values() for t in samples[base]):
        raise ValueError("downstream doc ID mismatch")
    for t, docs in samples[base].items():
        if abs(mean(docs.values()) - result["q0_accuracy"][t]) > 1e-9:
            raise ValueError("baseline accuracy differs from raw scores")
    for title, rows in (("vs_q0", result["vs_q0"]), ("direct", result["direct"])):
        for key, recorded in rows.items():
            left, right = key.split("_vs_") if title == "direct" else (key, None)
            differences = {t: [] for t in samples[base]}
            for fit in fits.values():
                a = samples[fit["policies"][left]["selected"]]
                b = samples[fit["policies"][right]["selected"]] if right else samples[base]
                for t in differences:
                    differences[t].append(100 * mean(v - b[t][k] for k, v in a[t].items()))
            if (any(abs(mean(d) - recorded["per_task_delta_pp"][t]) > 1e-8 for t, d in differences.items())
                    or any(abs(mean(d) - m) > 1e-8 for d, m in zip(zip(*differences.values()), recorded["per_fit_macro_delta_pp"], strict=True))
                    or abs(mean(mean(d) for d in differences.values()) - recorded["macro_delta_pp"]) > 1e-8):
                raise ValueError("reported downstream scores do not match samples")


def get(row, key):
    return row[key + "_delta"] if key in ("fit", "selection") else row["heldout_delta"][key]


def ci(result):
    return f"{pp(result['macro_delta_pp'])} [{', '.join(pp(v) for v in result['macro_ci_pp'])}]"


def report(decisions, result):
    model, fits = result["model"], decisions["fits"]
    states = decisions["states"]
    raw = {i: fit["rows"] for i, fit in result["language"]["fits"].items()}

    def tags(key):
        return {i: rec["policies"][key]["selected"] for i, rec in fits.items()}

    def rows(keys):
        return [raw[i][tag] for i, tag in keys.items()]

    def nll(keys):
        return [mean(get(row, metric) for row in rows(keys)) for metric in METRICS]

    def fails(keys):
        return "/".join(str(sum(get(row, metric) > 0 for row in rows(keys))) for metric in METRICS)

    def gain(keys):
        qgp = sum(fits[i]["predicted"][tag] for i, tag in keys.items())
        return ratio(-sum(row["fit_delta"] for row in rows(keys)) / qgp if qgp else None)

    def edits(keys):
        return "/".join(str(states[tag]["changed"]) for tag in keys.values())

    def table(keys):
        yield "| 方法 | 编辑数（0/17/33） | 验证次数（0/17/33） | Fit ΔNLL | 选择 ΔNLL | W2 ΔNLL | C4 ΔNLL | 退化窗数 | 实现率 | PIQA Δpp | ARC-Easy Δpp | 宏平均 Δpp［95% 区间］ |"
        yield "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|"
        for key in keys:
            t = tags(key)
            n = " | ".join(delta(v) for v in nll(t))
            validation = "/".join(str(f["policies"][key]["validations"]) for f in fits.values())
            ds = result["downstream"]["vs_q0"][key]
            yield (f"| {name(key)} | {edits(t)} | {validation} | {n} | {fails(t)} | {gain(t)} | "
                   f"{pp(ds['per_task_delta_pp']['piqa'])} | {pp(ds['per_task_delta_pp']['arc_easy'])} | {ci(ds)} |")
        yield ""

    def direct(keys):
        yield "| 直接比较 | Fit NLL 差 | 选择 NLL 差 | W2 NLL 差 | C4 NLL 差 | PIQA Δpp | ARC-Easy Δpp | 宏平均 Δpp［95% 区间］ | 各窗 Δpp |"
        yield "|---|---:|---:|---:|---:|---:|---:|---|---|"
        for key in keys:
            l, r = key.split("_vs_")
            n = " | ".join(delta(a - b) for a, b in zip(nll(tags(l)), nll(tags(r)), strict=True))
            ds = result["downstream"]["direct"][key]
            by_fit = "/".join(pp(v) for v in ds["per_fit_macro_delta_pp"])
            yield (f"| {name(l)} − {name(r)} | {n} | {pp(ds['per_task_delta_pp']['piqa'])} | "
                   f"{pp(ds['per_task_delta_pp']['arc_easy'])} | {ci(ds)} | {by_fit} |")
        yield ""

    display = "Llama-2-7B + PT²" if model == "llama" else "OPT-350M + Affine"
    if model == "llama":
        yield "## E10-A｜交换与五次验证对照"
        yield ""
        yield from table(k for k in NAMES if k.startswith("a_"))
        yield from direct(k for k in result["downstream"]["direct"] if k.startswith("a_"))
        yield "## E10-B｜等四次验证的分块对照"
        yield ""
        yield from table(k for k in NAMES if k.startswith("b_"))
        yield from direct(k for k in result["downstream"]["direct"] if k.startswith("b_"))
    yield f"## E10-C｜{display}"
    yield ""
    yield from table(f"c_{space}_{policy}" for space in SPACES for policy in POLICIES)
    yield from direct(k for k in result["downstream"]["direct"] if k.startswith("c_addition") and "_vs_c_removal" in k)
    yield "| 固定 8 编辑/层 | 全模型编辑数 | Fit ΔNLL | 选择 ΔNLL | W2 ΔNLL | C4 ΔNLL | 退化窗数 | 实现率 |"
    yield "|---|---:|---:|---:|---:|---:|---|---:|"
    for space in SPACES:
        t = {i: fit["fixed8"][space] for i, fit in fits.items()}
        n = " | ".join(delta(v) for v in nll(t))
        yield f"| {SPATIAL[space]} | {states[t['0']]['changed']} | {n} | {fails(t)} | {gain(t)} |"
    yield ""
    yield f"### {display} 的交换诊断"
    yield ""
    yield "| 策略 | Fit | 旧块 → 新块 | L(H) | L(HA) | L(HB) | L(HAB) | 条件交互 I | 交换收益 | 接受 |"
    yield "|---|---:|---|---:|---:|---:|---:|---:|---:|---|"
    for i, f in fits.items():
        for key, policy in f["policies"].items():
            if not key.endswith("_x"):
                continue
            x = policy["exchange"]
            if x is None:
                yield f"| {name(key)} | {i} | 无触发 | — | — | — | — | — | — | — |"
                continue
            losses = [f"{x['loss_'+k]:.6f}" for k in ("H", "HA", "HB", "HAB")]
            pieces = f"{x['dropped_block']+1} → {x['incoming_block']+1}"
            yield (f"| {name(key)} | {i} | {pieces} | {' | '.join(losses)} | {delta(x['interaction'])} | "
                   f"{delta(x['replacement_gain'])} | {'是' if x['accepted'] else '否'} |")
    yield ""
    yield f"### {display} 的成本"
    yield ""
    yield "| Fit | 缓存候选构建 s | 验证峰值 allocated GiB | reserved GiB | SDC s | SDC-5Block s | 五前缀 s | SDC-X s |"
    yield "|---:|---:|---:|---:|---:|---:|---:|---:|"
    for i, f in fits.items():
        methods = ("a_sdc", "a_sdc5", "a_prefix5", "a_x") if model == "llama" else ("c_free_sdc", "a_sdc5", "a_prefix5", "c_free_x")
        times = [f"{f['policies'][k]['seconds']:.3f}" if k in f["policies"] else "—" for k in methods]
        yield f"| {i} | {f['construction_seconds']:.3f} | {f['peak_allocated_gib']:.3f} | {f['peak_reserved_gib']:.3f} | {' | '.join(times)} |"
    yield ""
    counts = Counter(r["source"] for r in result["downstream"]["states"].values())
    yield (f"墙钟 {result['total_seconds']:.1f} s，拟合与留出评价 {result['language']['seconds']:.1f} s，"
           f"下游评价 {result['downstream']['seconds']:.1f} s。共 {sum(counts.values())} 个独立下游状态（含 Q0），其中现场评分 {counts['new']} 个。")
    yield ""


def plot(runs, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E0E4E7", lw=0.7)
        ax.axhline(0, color="#666D72", lw=0.9)
    colors = ("#2D6C9F", "#CC7640", "#398063")
    ax = axes[0]
    for j, ((fit, row), color) in enumerate(zip(runs["llama"][0]["fits"].items(), colors, strict=True)):
        x = row["policies"]["a_x"]["exchange"]
        if x is None:
            continue
        positions = [i + (j - 1) * 0.23 for i in range(3)]
        changes = [x[f"loss_{key}"] - x["loss_HA"] for key in ("H", "HAB", "HB")]
        ax.bar(positions, changes, width=0.20, color=color, label=f"Fit {fit}")
    ax.set_title("(a) Exchange trials on Llama", loc="left")
    ax.set_ylabel("Selection NLL above current H+A")
    ax.set_xticks(range(3), ("Parent H", "Add B to H+A", "Replace A with B"))
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1]
    for j, (model, label) in enumerate((("llama", "Llama + PT²"), ("opt", "OPT + Affine"))):
        contrasts = runs[model][1]["downstream"]["direct"]
        rows = [contrasts[f"c_addition_{p}_vs_c_removal_{p}"] for p in POLICIES]
        xs = [i + (j - 0.5) * 0.15 for i in range(3)]
        values = [r["macro_delta_pp"] for r in rows]
        errors = [[abs(v - r["macro_ci_pp"][end]) for v, r in zip(values, rows, strict=True)] for end in (0, 1)]
        ax.errorbar(xs, values, yerr=errors, fmt=("o", "s")[j], capsize=4, color=colors[j], label=label)
    ax.set_title("(b) Direction gap after composition", loc="left")
    ax.set_ylabel("Addition − Removal, accuracy (pp)")
    ax.set_xticks(range(3), ("Four prefixes", "SDC", "SDC-X"))
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", choices=("llama", "opt"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    text, runs = [], {}
    for model in (args.model,) if args.model else ("llama", "opt"):
        root = args.root / model
        decisions, result = read(root / "frozen_decisions.json"), read(root / "analysis.json")
        verify(root, decisions, result)
        text.extend(report(decisions, result))
        runs[model] = decisions, result
    rendered = "\n".join(text).rstrip() + "\n"
    if args.out:
        args.out.write_text(rendered)
    else:
        print(rendered, end="")
    if args.plot:
        if args.model:
            parser.error("--plot requires both models")
        plot(runs, args.plot)


if __name__ == "__main__":
    main()
