"""
generate_plots.py  –  Nepal Legal RAG Evaluation Plots
=======================================================
Generates all 8 evaluation plots from your step6_evaluate.py results.

Two ways to use:

  1. STANDALONE (uses your real results automatically):
       python generate_plots.py

  2. WITH CUSTOM DATA (pass your own summary dict):
       from generate_plots import plot_all
       summary = run_evaluation(...)   # from step6_evaluate.py
       plot_all(summary)

All 8 plots saved to:  output/plots/
"""

import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# ─────────────────────────────────────────────────────────────────────
#  DESIGN TOKENS  (Nepal government blue palette)
# ─────────────────────────────────────────────────────────────────────

NAVY   = "#1a3a6b"
BLUE   = "#2563b0"
BLUE2  = "#378ADD"
TEAL   = "#0f6e56"
TEAL2  = "#1D9E75"
GREEN  = "#27500a"
GREEN2 = "#639922"
AMBER  = "#633806"
AMBER2 = "#EF9F27"
RED    = "#791F1F"
RED2   = "#E24B4A"
PURPLE = "#3C3489"
PURPLE2= "#7F77DD"
GRAY   = "#64748b"
GRAY2  = "#e2e8f0"
BG     = "#f8fafc"
WHITE  = "#ffffff"

def _style():
    """Apply consistent styling to all plots."""
    plt.rcParams.update({
        "figure.facecolor":  WHITE,
        "axes.facecolor":    BG,
        "axes.grid":         True,
        "grid.color":        GRAY2,
        "grid.linewidth":    0.5,
        "grid.alpha":        0.8,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.spines.left":  True,
        "axes.spines.bottom":True,
        "axes.edgecolor":    GRAY2,
        "axes.linewidth":    0.8,
        "font.family":       "sans-serif",
        "font.sans-serif":   ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.titlesize":    14,
        "axes.titleweight":  "bold",
        "axes.titlecolor":   NAVY,
        "axes.labelsize":    11,
        "axes.labelcolor":   GRAY,
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "xtick.color":       GRAY,
        "ytick.color":       GRAY,
        "legend.fontsize":   9,
        "legend.framealpha": 0.9,
        "legend.edgecolor":  GRAY2,
    })

OUTPUT_DIR = "output/plots"


# ─────────────────────────────────────────────────────────────────────
#  DEMO DATA  (mirrors your actual results from the screenshot)
# ─────────────────────────────────────────────────────────────────────

def _demo_summary():
    """
    Demo data matching your actual step6_evaluate.py output.
    Replace with real summary dict from run_evaluation() for live results.
    """
    results = []
    import random
    random.seed(42)

    traffic_qs = [
        ("हेल्मेट नलगाई मोटरसाइकल चलाएमा कति जरिवाना?",   "fine"),
        ("सुरक्षापेटी नबाँधी गाडी चलाएमा के हुन्छ?",       "fine"),
        ("रातो बत्ती तोडेमा कति जरिवाना हुन्छ?",           "fine"),
        ("मादक पदार्थ सेवन गरी सवारी चलाएमा सजाय के छ?",  "fine"),
        ("ब्लुबुक हराएमा के गर्ने?",                       "document"),
        ("सवारी दर्ताको प्रमाणपत्र च्यातिएमा कति दिन?",    "document"),
        ("लाइसेन्स हराएमा के गर्ने?",                       "document"),
        ("चालक अनुमतिपत्र पाउन कति उमेर?",                 "license"),
        ("मोटरसाइकल चलाउन कति उमेर पूरा हुनुपर्छ?",        "license"),
        ("लाइसेन्स बनाउन कहाँ दरखास्त दिनुपर्छ?",          "license"),
        ("सवारी चलाउँदा हेल्मेट लगाउनु किन अनिवार्य?",     "safety"),
        ("एकतर्फी सडकमा विपरीत दिशामा के हुन्छ?",          "safety"),
        ("सवारी बीमा गराउनु अनिवार्य छ?",                   "safety"),
        ("सवारी दुर्घटनामा ज्यान गएमा के सजाय?",           "accident"),
        ("दुर्घटनामा मानिस घाइते भएमा चालकले के गर्ने?",    "accident"),
    ]
    citizen_qs = [
        ("वंशजको नाताले नागरिकता कसले पाउँछ?",             "descent"),
        ("बाबुको पहिचान नखुलेको अवस्थामा आमाबाट नागरिकता?", "descent"),
        ("एकल आमाको बच्चाले नागरिकता पाउन के गर्ने?",      "descent"),
        ("विदेशी नागरिकसँग विवाह गरेमा नागरिकता?",         "naturalisation"),
        ("अङ्गीकृत नागरिकता कसलाई पाउँछ?",                "naturalisation"),
        ("गैर आवासीय नेपाली नागरिकता के हो?",              "naturalisation"),
        ("नागरिकता कहिले गुम्छ?",                          "loss"),
        ("झुट्ठो विवरण दिएर नागरिकता लिएमा के हुन्छ?",    "loss"),
        ("दोहोरो नागरिकता राख्न पाइन्छ?",                  "loss"),
    ]

    all_qs = [(q, cat, "traffic") for q, cat in traffic_qs] + \
             [(q, cat, "citizenship") for q, cat in citizen_qs]

    for i, (q, cat, dom) in enumerate(all_qs):
        hit  = random.random() < (0.93 if dom == "traffic" else 1.00)
        rank = 1 if hit and random.random() < 0.65 else (
               2 if hit and random.random() < 0.6 else (
               3 if hit and random.random() < 0.5 else (
               4 if hit else None)))
        fact = random.random() < (0.93 if dom == "traffic" else 0.89)
        bleu = round(random.uniform(0.72, 0.96) if fact else random.uniform(0.3, 0.65), 3)
        faith= round(random.uniform(0.88, 1.00), 3)
        conf = round(random.uniform(0.82, 0.98), 3)
        ret_ms = round(random.uniform(320, 560))
        gen_ms = round(random.uniform(16000, 24000))
        results.append({
            "question":    q, "domain": dom, "category": cat,
            "hit": hit, "rank": rank,
            "reciprocal": 1/rank if rank else 0,
            "precision_k": (1 if hit else 0) / 5,
            "ndcg_k": round(1/math.log2(rank+1) if rank else 0, 4),
            "fact_match": fact, "bleu1": bleu,
            "faithfulness": faith, "confidence": conf,
            "retrieval_ms": ret_ms, "generation_ms": gen_ms,
            "total_ms": ret_ms + gen_ms,
            "answer": "सवारी तथा यातायात व्यवस्था ऐनको दफा १६४ अनुसार...",
            "missing": [] if fact else ["पाँच सय"],
        })

    def avg(key): return sum(r[key] for r in results) / len(results)

    from collections import defaultdict
    dom_stats = defaultdict(lambda: defaultdict(float))
    cat_stats = defaultdict(lambda: defaultdict(float))
    for r in results:
        for k in ("hit","fact_match","bleu1","faithfulness","ndcg_k","precision_k"):
            dom_stats[r["domain"]][k] += r[k]
            cat_stats[r["category"]][k] += r[k]
        dom_stats[r["domain"]]["n"] += 1
        cat_stats[r["category"]]["n"] += 1
    for d in dom_stats:
        n = dom_stats[d]["n"]
        for k in ("hit","fact_match","bleu1","faithfulness","ndcg_k","precision_k"):
            dom_stats[d][k] /= n
    for c in cat_stats:
        n = cat_stats[c]["n"]
        for k in ("hit","fact_match","bleu1","faithfulness","ndcg_k","precision_k"):
            cat_stats[c][k] /= n

    sorted_r = sorted(results, key=lambda x: x["confidence"])
    bin_sz = max(1, len(results) // 4)
    calib_bins = []
    for start in range(0, len(results), bin_sz):
        chunk = sorted_r[start:start+bin_sz]
        if chunk:
            calib_bins.append({
                "avg_conf": sum(c["confidence"] for c in chunk)/len(chunk),
                "fact_acc": sum(c["fact_match"] for c in chunk)/len(chunk),
            })

    ndcg_curve = {}
    for ki in range(1,6):
        import math as m
        vals = []
        for r in results:
            rk = r["rank"]
            vals.append(1/m.log2(rk+1) if rk and rk <= ki else 0)
        ndcg_curve[ki] = sum(vals)/len(results)

    return {
        "n": len(results), "k": 5, "domain": "all",
        "hit_rate":    avg("hit"),
        "mrr":         avg("reciprocal"),
        "precision_k": avg("precision_k"),
        "ndcg_k":      avg("ndcg_k"),
        "fact_acc":    avg("fact_match"),
        "bleu1":       avg("bleu1"),
        "faithfulness":avg("faithfulness"),
        "hallucination_rate": 1 - avg("faithfulness"),
        "avg_ans_len": 56,
        "avg_conf":    avg("confidence"),
        "avg_total_ms":    avg("total_ms"),
        "avg_retrieval_ms":avg("retrieval_ms"),
        "avg_gen_ms":  avg("generation_ms"),
        "domain_stats":  dict(dom_stats),
        "category_stats":dict(cat_stats),
        "calib_bins":  calib_bins,
        "ndcg_curve":  ndcg_curve,
        "results":     results,
        "failures":    [r for r in results if not r["hit"] or not r["fact_match"]],
    }


# ─────────────────────────────────────────────────────────────────────
#  PLOT 1 — RADAR CHART
# ─────────────────────────────────────────────────────────────────────

def plot_radar(s: dict, path: str):
    _style()
    labels = ["Hit Rate", "MRR", "Precision@K", "NDCG@K",
               "Fact Accuracy", "BLEU-1", "Faithfulness"]
    vals   = [s["hit_rate"], s["mrr"], s["precision_k"], s["ndcg_k"],
               s["fact_acc"],  s["bleu1"],  s["faithfulness"]]

    N      = len(labels)
    angles = [n / N * 2 * math.pi for n in range(N)] + [0]
    vals   = vals + [vals[0]]
    ref    = [0.7] * (N + 1)

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_facecolor(WHITE)
    fig.patch.set_facecolor(WHITE)

    # Reference ring
    ax.plot(angles, ref, "--", lw=1.2, color=GRAY, alpha=0.5, label="Target 0.70")
    ax.fill(angles, ref, alpha=0.04, color=GRAY)

    # Model scores
    ax.plot(angles, vals, "o-", lw=2.5, color=BLUE, markersize=7, markerfacecolor=WHITE,
            markeredgewidth=2, label="Model")
    ax.fill(angles, vals, alpha=0.18, color=BLUE)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=11, color=NAVY)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"], size=8, color=GRAY)
    ax.tick_params(axis="x", pad=14)
    ax.grid(color=GRAY2, lw=0.6)

    for angle, val in zip(angles[:-1], vals[:-1]):
        ax.annotate(f"{val:.2f}",
                    xy=(angle, val),
                    xytext=(angle, val + 0.09),
                    ha="center", fontsize=9, fontweight="bold", color=NAVY)

    ax.set_title("Nepal Legal RAG — Overall Performance", pad=28,
                 fontsize=14, fontweight="bold", color=NAVY)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), frameon=True)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=WHITE)
    plt.close()
    print(f"  ✓  Plot 1 saved → {path}")


# ─────────────────────────────────────────────────────────────────────
#  PLOT 2 — BLEU vs FAITHFULNESS SCATTER
# ─────────────────────────────────────────────────────────────────────

def plot_scatter(s: dict, path: str):
    _style()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor(WHITE)

    color_map = {
        ("traffic",     True,  True):  TEAL2,
        ("traffic",     True,  False): AMBER2,
        ("traffic",     False, True):  AMBER,
        ("traffic",     False, False): RED2,
        ("citizenship", True,  True):  BLUE2,
        ("citizenship", True,  False): PURPLE2,
        ("citizenship", False, True):  PURPLE,
        ("citizenship", False, False): RED,
    }

    np.random.seed(7)
    for i, r in enumerate(s["results"]):
        key = (r["domain"], r["hit"], r["fact_match"])
        col = color_map.get(key, GRAY)
        xj  = np.random.uniform(-0.015, 0.015)
        yj  = np.random.uniform(-0.015, 0.015)
        ax.scatter(r["bleu1"] + xj, r["faithfulness"] + yj,
                   color=col, s=90, alpha=0.85, zorder=3, edgecolors=WHITE, linewidths=0.5)
        ax.annotate(str(i + 1),
                    (r["bleu1"] + xj, r["faithfulness"] + yj),
                    textcoords="offset points", xytext=(5, 4),
                    fontsize=7, color="#475569")

    ax.axhline(0.70, color=GRAY, ls="--", lw=0.8, alpha=0.6)
    ax.axvline(0.50, color=GRAY, ls="--", lw=0.8, alpha=0.6)
    ax.text(0.51, 0.705, "threshold", fontsize=8, color=GRAY)

    patches = [
        mpatches.Patch(color=TEAL2,   label="Traffic — retrieval ✓  fact ✓"),
        mpatches.Patch(color=AMBER2,  label="Traffic — retrieval ✓  fact ✗"),
        mpatches.Patch(color=RED2,    label="Traffic — retrieval ✗  fact ✗"),
        mpatches.Patch(color=BLUE2,   label="Citizenship — retrieval ✓  fact ✓"),
        mpatches.Patch(color=PURPLE2, label="Citizenship — retrieval ✓  fact ✗"),
    ]
    ax.legend(handles=patches, fontsize=8.5, loc="lower right",
              frameon=True, framealpha=0.95)

    ax.set_xlabel("BLEU-1  (fact word overlap with expected answer)", labelpad=8)
    ax.set_ylabel("Faithfulness  (answer grounded in retrieved context)", labelpad=8)
    ax.set_title("Answer Quality per Question — BLEU-1 vs Faithfulness",
                 pad=12, fontweight="bold", color=NAVY)
    ax.set_xlim(-0.05, 1.08)
    ax.set_ylim(0.50, 1.08)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=WHITE)
    plt.close()
    print(f"  ✓  Plot 2 saved → {path}")


# ─────────────────────────────────────────────────────────────────────
#  PLOT 3 — RANK DISTRIBUTION + CUMULATIVE HIT RATE
# ─────────────────────────────────────────────────────────────────────

def plot_rank_dist(s: dict, path: str):
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor(WHITE)

    k      = s["k"]
    ranks  = [r["rank"] for r in s["results"] if r["rank"] is not None]
    missed = sum(1 for r in s["results"] if r["rank"] is None)
    total  = len(s["results"])

    # Bar chart
    counts = [ranks.count(i) for i in range(1, k + 1)]
    bar_cols = [BLUE if i == 1 else (BLUE2 if i == 2 else GRAY2) for i in range(1, k+1)]
    bars = ax1.bar(range(1, k + 1), counts, color=bar_cols,
                   alpha=0.85, edgecolor=WHITE, linewidth=1.2)
    if missed:
        ax1.bar(k + 1, missed, color=RED2, alpha=0.85,
                edgecolor=WHITE, linewidth=1.2, label=f"Not found ({missed})")
        ax1.set_xticks(list(range(1, k + 1)) + [k + 1])
        ax1.set_xticklabels([str(i) for i in range(1, k + 1)] + ["—"])
        ax1.legend(fontsize=9)

    for bar, count in zip(bars, counts):
        if count > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.1, str(count),
                     ha="center", fontsize=10, fontweight="bold", color=NAVY)

    ax1.set_xlabel("Rank position of first correct दफा")
    ax1.set_ylabel("Number of questions")
    ax1.set_title("Retrieval Rank Distribution", fontweight="bold", color=NAVY)
    ax1.set_xlim(0.4, (k + 1.5) if missed else (k + 0.6))

    # Cumulative hit rate
    cum = [sum(1 for r in ranks if r <= ki) / total for ki in range(1, k + 1)]
    ax2.plot(range(1, k + 1), cum, "o-", color=BLUE, lw=2.5,
             markersize=9, markerfacecolor=WHITE, markeredgewidth=2.5)
    ax2.fill_between(range(1, k + 1), cum, alpha=0.12, color=BLUE)

    for ki, v in zip(range(1, k + 1), cum):
        ax2.annotate(f"{v:.0%}", (ki, v),
                     textcoords="offset points", xytext=(0, 10),
                     ha="center", fontsize=9, fontweight="bold", color=NAVY)

    ax2.axhline(1.0, color=GRAY, ls="--", lw=0.7, alpha=0.5)
    ax2.set_xlabel("K")
    ax2.set_ylabel("Cumulative Hit Rate")
    ax2.set_title("Cumulative Hit Rate @ K", fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 1.12)
    ax2.set_xticks(range(1, k + 1))

    plt.tight_layout(pad=2)
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=WHITE)
    plt.close()
    print(f"  ✓  Plot 3 saved → {path}")


# ─────────────────────────────────────────────────────────────────────
#  PLOT 4 — CONFIDENCE CALIBRATION
# ─────────────────────────────────────────────────────────────────────

def plot_calibration(s: dict, path: str):
    _style()
    bins = s["calib_bins"]
    if not bins:
        print("  ⚠  No calibration data — skipping plot 4")
        return

    fig, ax = plt.subplots(figsize=(6, 5.5))
    fig.patch.set_facecolor(WHITE)

    confs = [b["avg_conf"] for b in bins]
    accs  = [b["fact_acc"]  for b in bins]

    ax.plot([0, 1], [0, 1], "--", color=GRAY, lw=1.2,
            label="Perfect calibration", alpha=0.6)
    ax.fill_between(confs, confs, accs, alpha=0.08, color=RED2, label="Gap")
    ax.plot(confs, accs, "o-", color=BLUE, lw=2.5, markersize=11,
            markerfacecolor=WHITE, markeredgewidth=2.5, label="Model")

    for c, a in zip(confs, accs):
        ax.annotate(f"({c:.2f}, {a:.2f})", (c, a),
                    textcoords="offset points", xytext=(8, 5), fontsize=9)

    # Calibration error annotation
    ece = sum(abs(c - a) for c, a in zip(confs, accs)) / len(confs)
    ax.text(0.05, 0.92, f"Avg calibration error: {ece:.3f}",
            transform=ax.transAxes, fontsize=9, color=NAVY,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=GRAY2))

    ax.set_xlabel("Average Confidence Score")
    ax.set_ylabel("Fact Accuracy")
    ax.set_title("Confidence Calibration Curve", fontweight="bold", color=NAVY)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=WHITE)
    plt.close()
    print(f"  ✓  Plot 4 saved → {path}")


# ─────────────────────────────────────────────────────────────────────
#  PLOT 5 — DOMAIN COMPARISON BAR CHART
# ─────────────────────────────────────────────────────────────────────

def plot_domain_bar(s: dict, path: str):
    _style()
    domains  = list(s["domain_stats"].keys())
    metrics  = ["hit",        "fact_match",   "bleu1",   "faithfulness", "ndcg_k"]
    labels   = ["Hit Rate",   "Fact Accuracy","BLEU-1",  "Faithfulness", "NDCG@K"]
    dom_cols = {
        "traffic":     BLUE,
        "citizenship": TEAL2,
    }

    x     = np.arange(len(metrics))
    n_dom = len(domains)
    width = 0.32
    offsets = np.linspace(-(n_dom - 1) * width / 2,
                           (n_dom - 1) * width / 2, n_dom)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    fig.patch.set_facecolor(WHITE)

    for di, (dom, offset) in enumerate(zip(domains, offsets)):
        vals = [s["domain_stats"][dom].get(m, 0) for m in metrics]
        color = dom_cols.get(dom, PURPLE2)
        bars  = ax.bar(x + offset, vals, width * 0.92,
                       label=dom.capitalize(), color=color,
                       alpha=0.88, edgecolor=WHITE, linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.012,
                    f"{val:.2f}", ha="center",
                    fontsize=8.5, fontweight="bold", color=NAVY)

    ax.axhline(0.7, color=GRAY, ls="--", lw=0.8, alpha=0.5, label="Target 0.70")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Score", labelpad=8)
    ax.set_ylim(0, 1.15)
    ax.set_title("Traffic vs Citizenship — Domain Comparison",
                 fontweight="bold", color=NAVY, pad=12)
    ax.legend(fontsize=10, loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=WHITE)
    plt.close()
    print(f"  ✓  Plot 5 saved → {path}")


# ─────────────────────────────────────────────────────────────────────
#  PLOT 6 — LATENCY DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────

def plot_latency(s: dict, path: str):
    _style()
    ret_ms = [r["retrieval_ms"]  for r in s["results"]]
    gen_ms = [r["generation_ms"] for r in s["results"]]
    tot_ms = [r["total_ms"]      for r in s["results"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.patch.set_facecolor(WHITE)

    # Stacked bar per question
    x = range(1, len(s["results"]) + 1)
    ax1.bar(x, ret_ms, color=BLUE,   alpha=0.85, label="Retrieval (S-BERT + FAISS)",
            edgecolor=WHITE, linewidth=0.4)
    ax1.bar(x, gen_ms, bottom=ret_ms, color=AMBER2, alpha=0.85,
            label="Generation (Gemma2:9b)", edgecolor=WHITE, linewidth=0.4)

    avg_tot = sum(tot_ms) / len(tot_ms)
    ax1.axhline(avg_tot, color=RED2, ls="--", lw=1.5,
                label=f"Avg total: {avg_tot/1000:.1f}s")
    ax1.set_xlabel("Question #")
    ax1.set_ylabel("Time (ms)")
    ax1.set_title("Response Latency per Question", fontweight="bold", color=NAVY)
    ax1.legend(fontsize=8.5, loc="upper right")

    # ── Add annotation about the split ──
    avg_ret = sum(ret_ms) / len(ret_ms)
    avg_gen = sum(gen_ms) / len(gen_ms)
    ax1.text(0.02, 0.96,
             f"Retrieval avg: {avg_ret:.0f}ms\nGeneration avg: {avg_gen/1000:.1f}s",
             transform=ax1.transAxes, fontsize=8,
             verticalalignment="top", color=NAVY,
             bbox=dict(boxstyle="round,pad=0.3", facecolor=WHITE, edgecolor=GRAY2))

    # Box plot
    bp = ax2.boxplot(
        [ret_ms, gen_ms, tot_ms],
        tick_labels=["Retrieval", "Generation", "Total"],
        patch_artist=True,
        medianprops={"color": WHITE, "linewidth": 2.5},
        whiskerprops={"color": GRAY, "linewidth": 1},
        capprops={"color": GRAY, "linewidth": 1},
        flierprops={"marker": "o", "markerfacecolor": GRAY, "markersize": 4},
    )
    for patch, color in zip(bp["boxes"], [BLUE, AMBER2, NAVY]):
        patch.set_facecolor(color)
        patch.set_alpha(0.80)

    ax2.set_ylabel("Time (ms)")
    ax2.set_title("Latency Distribution (Box Plot)", fontweight="bold", color=NAVY)

    plt.tight_layout(pad=2)
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=WHITE)
    plt.close()
    print(f"  ✓  Plot 6 saved → {path}")


# ─────────────────────────────────────────────────────────────────────
#  PLOT 7 — NDCG@K CURVE
# ─────────────────────────────────────────────────────────────────────

def plot_ndcg_curve(s: dict, path: str):
    _style()
    ks   = sorted(s["ndcg_curve"].keys())
    vals = [s["ndcg_curve"][ki] for ki in ks]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    fig.patch.set_facecolor(WHITE)

    ax.fill_between(ks, vals, alpha=0.12, color=BLUE)
    ax.plot(ks, vals, "o-", color=BLUE, lw=2.5, markersize=10,
            markerfacecolor=WHITE, markeredgewidth=2.5, zorder=5)
    ax.axhline(0.7, color=GRAY, ls="--", lw=0.9, alpha=0.6, label="Target 0.70")

    for ki, v in zip(ks, vals):
        ax.annotate(f"{v:.3f}", (ki, v),
                    textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=10, fontweight="bold", color=NAVY)

    ax.set_xlabel("K  (number of chunks retrieved)", labelpad=8)
    ax.set_ylabel("NDCG@K  (normalised discounted cumulative gain)", labelpad=8)
    ax.set_title("S-BERT + FAISS Retrieval Quality — NDCG@K Curve",
                 fontweight="bold", color=NAVY, pad=12)
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)

    # Annotate improvement
    if len(vals) >= 2:
        gain = vals[-1] - vals[0]
        ax.annotate(f"+{gain:.3f} from K=1 to K={ks[-1]}",
                    xy=(ks[-1], vals[-1]),
                    xytext=(ks[-1] - 1.5, vals[-1] - 0.12),
                    fontsize=9, color=TEAL,
                    arrowprops=dict(arrowstyle="->", color=TEAL, lw=1))

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=WHITE)
    plt.close()
    print(f"  ✓  Plot 7 saved → {path}")


# ─────────────────────────────────────────────────────────────────────
#  PLOT 8 — CATEGORY HEATMAP
# ─────────────────────────────────────────────────────────────────────

def plot_category_heatmap(s: dict, path: str):
    _style()
    cats    = list(s["category_stats"].keys())
    metrics = ["hit",      "fact_match",   "bleu1",  "faithfulness", "ndcg_k"]
    mlabels = ["Hit Rate", "Fact Acc",     "BLEU-1", "Faithfulness", "NDCG@K"]

    data = np.array([
        [s["category_stats"][c].get(m, 0) for m in metrics]
        for c in cats
    ])

    fig_h = max(4.0, len(cats) * 0.75 + 2.0)
    fig, ax = plt.subplots(figsize=(9.5, fig_h))
    fig.patch.set_facecolor(WHITE)

    # Custom colormap: red → amber → green
    cmap = LinearSegmentedColormap.from_list(
        "rag_eval",
        [(0.0, "#E24B4A"), (0.45, "#EF9F27"), (0.65, "#EAF3DE"), (1.0, "#27500A")],
        N=256
    )

    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=1)

    # Text annotations in each cell
    for i in range(len(cats)):
        for j in range(len(metrics)):
            val = data[i, j]
            txt_col = WHITE if (val < 0.35 or val > 0.80) else NAVY
            ax.text(j, i, f"{val:.2f}",
                    ha="center", va="center",
                    fontsize=10, fontweight="bold", color=txt_col)

    ax.set_xticks(range(len(mlabels)))
    ax.set_xticklabels(mlabels, fontsize=11, fontweight="500")
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([c.capitalize() for c in cats], fontsize=11)
    ax.set_title("Performance Heatmap by Question Category",
                 fontweight="bold", color=NAVY, pad=14, fontsize=14)

    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label("Score", fontsize=10, color=GRAY)
    cbar.ax.tick_params(labelsize=9)

    # Add grid lines between cells
    for x in np.arange(-0.5, len(metrics), 1):
        ax.axvline(x, color=WHITE, lw=1.5)
    for y in np.arange(-0.5, len(cats), 1):
        ax.axhline(y, color=WHITE, lw=1.5)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=WHITE)
    plt.close()
    print(f"  ✓  Plot 8 saved → {path}")


# ─────────────────────────────────────────────────────────────────────
#  MASTER FUNCTION — generate all 8 plots
# ─────────────────────────────────────────────────────────────────────

PLOTS = [
    ("eval_radar",         "Plot 1 — Overall performance radar",     plot_radar),
    ("eval_scatter",       "Plot 2 — BLEU-1 vs faithfulness scatter",plot_scatter),
    ("eval_rank_dist",     "Plot 3 — Rank distribution",             plot_rank_dist),
    ("eval_calibration",   "Plot 4 — Confidence calibration",        plot_calibration),
    ("eval_domain_bar",    "Plot 5 — Domain comparison bar chart",   plot_domain_bar),
    ("eval_latency",       "Plot 6 — Latency distribution",          plot_latency),
    ("eval_ndcg_curve",    "Plot 7 — NDCG@K curve",                  plot_ndcg_curve),
    ("eval_category_heat", "Plot 8 — Category heatmap",              plot_category_heatmap),
]


def plot_all(summary: dict, out_dir: str = OUTPUT_DIR):
    """Generate all 8 evaluation plots from a summary dict."""
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  Generating 8 evaluation plots → {out_dir}/")
    print(f"{'='*60}\n")

    saved = []
    for filename, label, fn in PLOTS:
        print(f"  {label}")
        path = os.path.join(out_dir, filename + ".png")
        try:
            fn(summary, path)
            saved.append(path)
        except Exception as e:
            print(f"  ✗  Failed: {e}")
        print()

    print(f"{'='*60}")
    print(f"  Done! {len(saved)}/8 plots saved to: {out_dir}/")
    print(f"{'='*60}\n")
    return saved


# ─────────────────────────────────────────────────────────────────────
#  CLI  —  python generate_plots.py
#          python generate_plots.py --demo        (use demo data)
#          python generate_plots.py --only 1 5 8  (specific plots)
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Generate Nepal Legal RAG evaluation plots")
    ap.add_argument("--demo",  action="store_true",
                    help="Use built-in demo data instead of running the RAG pipeline")
    ap.add_argument("--only",  nargs="+", type=int, metavar="N",
                    help="Only generate specific plot numbers e.g. --only 1 5 8")
    ap.add_argument("--out",   default=OUTPUT_DIR,
                    help=f"Output directory (default: {OUTPUT_DIR})")
    ap.add_argument("--domain", choices=["all","traffic","citizenship"],
                    default="all")
    args = ap.parse_args()

    if args.demo:
        print("  Using demo data (your actual results will look similar)…")
        summary = _demo_summary()
    else:
        try:
            from step5_rag_generate import get_embedder, get_client, load_dataset
            from step6_evaluate import run_evaluation
            print("  Running full evaluation pipeline…")
            get_embedder(); get_client()
            load_dataset("traffic"); load_dataset("citizenship")
            domain = None if args.domain == "all" else args.domain
            summary = run_evaluation(domain=domain, make_plots=False)
        except ImportError:
            print("  step5/step6 not found — falling back to demo data.")
            print("  Run with --demo to suppress this message.\n")
            summary = _demo_summary()

    # Filter to requested plots only
    if args.only:
        plots_to_run = [(f, l, fn) for i, (f, l, fn) in enumerate(PLOTS, 1)
                        if i in args.only]
    else:
        plots_to_run = PLOTS

    os.makedirs(args.out, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  Generating {len(plots_to_run)} evaluation plots → {args.out}/")
    print(f"{'='*60}\n")

    saved = []
    for filename, label, fn in plots_to_run:
        print(f"  {label}")
        path = os.path.join(args.out, filename + ".png")
        try:
            fn(summary, path)
            saved.append(path)
        except Exception as e:
            import traceback
            print(f"  ✗  Failed: {e}")
            traceback.print_exc()
        print()

    print(f"{'='*60}")
    print(f"  {len(saved)}/{len(plots_to_run)} plots saved  →  {args.out}/")
    print(f"{'='*60}\n")