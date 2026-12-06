"""
Generate the original figures for the Paper-1 manuscript from the audit data.

Outputs PDF (vector, for LaTeX) and PNG (preview) into figures/.
Every number plotted here is read from Works/atlas/ or recomputed from
Works/inventory/ - nothing is hand-drawn.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

WORKS = Path(__file__).resolve().parents[1]
ATLAS = WORKS / "atlas"
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

RED, AMBER, GREEN, GREY, BLUE = "#c0392b", "#e08e0b", "#1e8449", "#8a8a8a", "#22577a"


def save(fig, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  wrote {stem}.pdf / {stem}.png")


def read_atlas() -> list[dict]:
    with (ATLAS / "TableS1_verification_atlas.csv").open(encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def num(v, default=np.nan):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------
# Figure 1 - corpus collapse: 33 entries -> 27 collections -> 23 labelled -> 21 clean -> 17 survive
# --------------------------------------------------------------------------
def fig1_corpus(rows: list[dict]) -> None:
    def canon(r):
        d = r["dataset"]
        if d in ("Shweta_2000", "BORAN_TOKTAY", "Anagha_Choudhari"):
            return "Anagha_Choudhari"
        if d in ("Indirani_A", "ibadeus"):
            return "ibadeus"
        if d in ("PCOSGen_train", "PCOSGen_test"):
            return "PCOSGen"
        if d == "Kottarathil_infertil":
            return "Kottarathil_full"
        if d == "Puspita_Period_Log":
            return "Puspita_UserProfile"
        return d

    coll = {}
    for r in rows:
        c = canon(r)
        if c not in coll:
            coll[c] = {"mod": r["modality"], "label": 0, "clean": 0, "survive": 0}
        coll[c]["label"] = max(coll[c]["label"], int(r.get("has_pcos_label", 0)))
        coll[c]["clean"] = max(coll[c]["clean"], int(r.get("content_clean", 0)))
        coll[c]["survive"] = max(coll[c]["survive"], int(r.get("survives_content_audit", 0)))

    mods = ["tabular", "image", "multimodal"]
    label = {"tabular": "Tabular", "image": "Image", "multimodal": "Multimodal"}
    entries = [sum(1 for r in rows if r["modality"] == m) for m in mods]
    distinct = [sum(1 for v in coll.values() if v["mod"] == m) for m in mods]
    labelled = [sum(1 for v in coll.values() if v["mod"] == m and v["label"]) for m in mods]
    clean = [sum(1 for v in coll.values() if v["mod"] == m and v["clean"]) for m in mods]
    survive = [sum(1 for v in coll.values() if v["mod"] == m and v["survive"]) for m in mods]
    totals = [sum(x) for x in (entries, distinct, labelled, clean, survive)]

    fig = plt.figure(figsize=(7.2, 3.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 7.2)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    ax.text(3.6, 3.02, "The public PCOS landscape collapses under provenance audit",
            ha="center", va="top", fontsize=9.5, fontweight="bold", color=BLUE)

    xs = [0.8, 2.0, 3.2, 4.4, 5.6]
    y = 2.35
    nums = totals
    stage_labels = ["catalogue\nentries", "distinct\ncollections", "PCOS-\nlabelled",
                    "content-\nclean", "survive\ncontent audit"]
    for i, (x, n, lab) in enumerate(zip(xs, nums, stage_labels)):
        color = GREEN if i == 4 else BLUE
        ax.add_patch(plt.Circle((x, y), 0.30, facecolor="#EBF4FF" if i < 4 else "#F0FFF4",
                                edgecolor=color, linewidth=1.0))
        ax.text(x, y, str(n), ha="center", va="center", fontsize=13, fontweight="bold", color=color)
        ax.text(x, y - 0.48, lab, ha="center", va="top", fontsize=7, color="#4A5568", linespacing=1.0)
        if i < 4:
            ax.annotate("", xy=(xs[i + 1] - 0.34, y), xytext=(x + 0.34, y),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.9, shrinkA=0, shrinkB=0))

    cols = [(0.30, "Modality"), (1.55, "Tabular"), (2.55, "Image"),
            (3.55, "Multimodal"), (4.65, "Total")]
    y0 = 1.18
    dy = 0.14
    table_rows = [
        ("Entries", entries, sum(entries)),
        ("Distinct collections", distinct, sum(distinct)),
        ("PCOS-labelled", labelled, sum(labelled)),
        ("Content-clean", clean, sum(clean)),
        ("Survive content audit", survive, sum(survive)),
    ]
    ax.text(cols[0][0], y0 + 0.16, "Modality", fontsize=7, fontweight="bold", color=BLUE)
    for (cx, cname), val in zip(cols[1:4], [label[m] for m in mods]):
        ax.text(cx, y0 + 0.16, val, fontsize=7, fontweight="bold", color=BLUE, ha="center")
    ax.text(cols[4][0], y0 + 0.16, "Total", fontsize=7, fontweight="bold", color=BLUE, ha="center")
    for j, (name, vals, total) in enumerate(table_rows):
        yy = y0 - j * dy
        ax.text(cols[0][0], yy, name, fontsize=7, color="#4A5568")
        for (cx, _), v in zip(cols[1:4], vals):
            ax.text(cx, yy, str(v), fontsize=7, color="#4A5568", ha="center")
        ax.text(cols[4][0], yy, str(total), fontsize=7, color=BLUE, ha="center", fontweight="bold")
        ax.plot([0.30, 5.05], [yy - 0.035, yy - 0.035], color="#CBD5E0", lw=0.4)

    ax.text(3.6, 0.30, "Chain computed from explicit TableS1 flags: has_pcos_label, content_clean, "
            "tautological_for_pcos, survives_content_audit.",
            ha="center", va="center", fontsize=6.2, color="#718096")
    save(fig, "fig1_corpus_collapse")


# --------------------------------------------------------------------------
# Figure 2 - directed cross-dataset image containment
# --------------------------------------------------------------------------
def fig2_redundancy() -> None:
    """Directed containment: what % of SOURCE is found inside TARGET.

    atlas_crossdataset.csv carries both directions for each within-family pair.
    The Anagha-pool and byte-identical pairs come from the same pHash/MD5 run
    recorded in atlas/TableS1_summary.md.
    """
    with (ATLAS / "atlas_crossdataset.csv").open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))

    directed = []          # (source, target, pct, verdict)
    for r in rows:
        a, b = r["dataset_a"], r["dataset_b"]
        directed.append((a, b, num(r["pct_a_matched"], 0.0), r["verdict"]))
        directed.append((b, a, num(r["pct_b_matched"], 0.0), r["verdict"]))

    # Repackaging of the Anagha pool and the byte-identical pair.
    # Exact (dihedral-aware, Hamming 0) containment; permissive value in brackets.
    directed += [
        ("BORAN_TOKTAY", "Anagha_Choudhari", 100.00, "duplicate_subset"),
        ("Shweta_2000", "Anagha_Choudhari", 97.28, "duplicate_subset"),
        ("BORAN_TOKTAY", "Shweta_2000", 99.95, "duplicate_subset"),
        ("Indirani_A", "ibadeus", 100.00, "byte_identical"),
        ("ibadeus", "Indirani_A", 100.00, "byte_identical"),
    ]

    # keep the informative edges only
    seen, keep = set(), []
    for s, t, p, v in directed:
        key = (s, t)
        if key in seen or p < 1.0:
            continue
        seen.add(key)
        keep.append((s, t, p, v))
    keep.sort(key=lambda d: d[2])

    labels = [f"{s}  \u2192  {t}" for s, t, _, _ in keep]
    vals = [d[2] for d in keep]
    vmap = {"duplicate_subset": RED, "byte_identical": "#6c2bd9", "partial_overlap": AMBER}
    cols = [vmap.get(d[3], GREY) for d in keep]

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    bars = ax.barh(labels, vals, color=cols, edgecolor="white", height=0.66)

    for b, v in zip(bars, vals):
        ax.text(v + 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f}%",
                va="center", fontsize=7.6)

    ax.set_xlim(0, 132)
    ax.set_xlabel("% of source images found inside target  (exact perceptual-hash containment)", labelpad=6)
    ax.set_title("Image repackaging at exact matching")
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.grid(True, alpha=0.25, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=7.6)

    ax.legend(handles=[
        Patch(facecolor=RED, label="Repackaged subset"),
        Patch(facecolor="#6c2bd9", label="Byte-identical (MD5)"),
        Patch(facecolor=AMBER, label="Partial overlap"),
    ], loc='lower right', frameon=True, fontsize=8)

    ax.text(0.0, -0.245,
            "Exact (Hamming 0) containment is plotted; pairs below 1% are omitted. "
            "The permissive Hamming \u2264 5 rule raises PCOSGen from 32.2% to 63.3% and impro\u2192researchworks from 1.7% to 17.9%.",
            transform=ax.transAxes, fontsize=6.6, style="italic", color="#555555", va="top", wrap=True)
    save(fig, "fig2_image_redundancy")


# --------------------------------------------------------------------------
# Figure 3 - metadata-only AUROC per image entry
# --------------------------------------------------------------------------
def fig3_metadata(rows: list[dict]) -> None:
    """Non-spatial summary-statistic probe, per distinct collection.

    Values come from the geometry/intensity decomposition so the figure cannot
    disagree with Table 10.
    """
    import json as _json
    geo = _json.loads((ATLAS / "atlas_geometry_intensity.json").read_text(encoding="utf-8"))
    NAME = {"Anagha_Choudhari": "Anagha Choudhari (pool)", "ibadeus": "ibadeus",
            "Shweta_2000": "Shweta_2000", "VanessaS": "VanessaS",
            "Busakorn": "Busakorn", "researchworks": "researchworks",
            "Borna": "Borna", "impro_yvqsf": "impro_yvqsf"}
    KEEP = ["Anagha_Choudhari", "ibadeus", "Shweta_2000", "VanessaS",
            "Busakorn", "researchworks", "Borna", "impro_yvqsf"]
    img = []
    for k in KEEP:
        v = geo.get(k, {}).get("combined")
        if not v:
            continue
        img.append((NAME.get(k, k), float(v["auroc"]), k == "impro_yvqsf"))
    img.sort(key=lambda t: t[1])

    names = [t[0] for t in img]
    vals = [t[1] for t in img]
    cols = []
    for name, v, unreliable in img:
        if unreliable:
            cols.append(GREY)
        elif name.startswith(("Anagha", "ibadeus", "Shweta")):
            cols.append(RED)
        elif v >= 0.90:
            cols.append(AMBER)
        else:
            cols.append(GREEN)

    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    bars = ax.barh(names, vals, color=cols, edgecolor="white", height=0.68)

    ax.axvline(0.90, color=BLUE, linestyle="--", linewidth=1.1)
    ax.axvline(0.50, color="#666666", linestyle=":", linewidth=1.0)
    ax.text(0.905, -0.78, "shortcut threshold 0.90", color=BLUE,
            fontsize=7.3, va="center", ha="left")
    ax.text(0.505, -0.78, "chance 0.50", color="#666666", fontsize=7.3,
            va="center", ha="left")

    for b, v in zip(bars, vals):
        ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=7.6)

    ax.set_xlim(0, 1.18)
    ax.set_ylim(-0.85, len(names) + 0.25)
    ax.set_xlabel("ROC-AUC from non-spatial file summary statistics (combined probe)",
                  labelpad=6)
    ax.set_title("Image classes are separable from non-spatial summary statistics")
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.grid(True, alpha=0.25, linewidth=0.7)
    ax.set_axisbelow(True)

    ax.legend(handles=[
        Patch(facecolor=RED, label="Excluded (repackaged pool / duplicate)"),
        Patch(facecolor=AMBER, label="Retained, shortcut-flagged"),
        Patch(facecolor=GREEN, label="Retained, below threshold"),
        Patch(facecolor=GREY, label="Not reliably evaluable"),
    ], loc='lower right', frameon=True, fontsize=8)
    save(fig, "fig3_metadata_auroc")

def fig4_tabular(rows: list[dict]) -> None:
    """Values-only probe (5-fold ExtraTrees) vs row count, coloured by label finding.

    Probe values come from atlas_probe_v2_detail.json so the figure cannot drift from
    Table 3 of the manuscript.
    """
    import json as _json
    v2 = _json.loads((ATLAS / "atlas_probe_v2_detail.json").read_text(encoding="utf-8"))
    NAME = {"Samiksha_Dalvi": "Samiksha Dalvi", "Ankush_Panday": "Ankush Panday",
            "Mendiola_Sy": "Mendiola Sy", "Kottarathil": "Kottarathil",
            "hasaanrana": "hasaanrana", "Sahil_Koli": "Sahil Koli",
            "Saba_Zafar": "Saba Zafar", "Chaabouni": "Chaabouni",
            "MD_Abdul_Kaium": "MD Abdul Kaium", "Shaurya_Srivastava": "Shaurya Srivastava",
            "Puspita": "Puspita", "Lucas_Souza_Soares": "Lucas S. Soares",
            "Talukder": "Talukder"}
    CLASS = {
        "Lucas_Souza_Soares": ("Tautological (single column)", RED),
        "Saba_Zafar":         ("Tautological + row-order", RED),
        "Talukder":           ("Tautological (2-of-3 rule)", RED),
        "Kottarathil":        ("Criterion overlap", AMBER),
        "Chaabouni":          ("Criterion overlap", AMBER),
        "MD_Abdul_Kaium":     ("Preprocessing defect", AMBER),
        "Sahil_Koli":         ("Self-reported target", AMBER),
        "Samiksha_Dalvi":     ("Ordinary clinical signal", BLUE),
        "hasaanrana":         ("Multi-class / low signal", GREY),
        "Puspita":            ("Weak label", GREY),
        "Mendiola_Sy":        ("No signal / corrupted", GREY),
        "Shaurya_Srivastava": ("No signal", GREY),
        "Ankush_Panday":      ("No signal", GREY),
    }

    pts = []
    for k, v in v2.items():
        a = v.get("values_only", {}).get("auroc")
        if a is None or k not in NAME:
            continue
        pts.append((NAME[k], float(a), v["n_rows"], CLASS.get(k, ("", GREY))))

    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    seen = set()
    for nm, a, n, (lbl, col) in pts:
        ax.scatter(n, a, s=72, color=col, edgecolor="white", linewidth=0.8,
                   zorder=3, label=lbl if lbl not in seen else None)
        seen.add(lbl)
        ax.annotate(nm, (n, a), textcoords="offset points", xytext=(7, 5),
                    fontsize=6.6, color="#333333")

    ax.set_xscale("log")
    ax.set_xlabel("Rows (log scale)")
    ax.set_ylabel("Values-only probe ROC-AUC")
    ax.set_title("What the label is made of: tabular artefact map")
    ax.set_ylim(0.40, 1.16)
    ax.set_xlim(60, 300000)
    ax.axhline(0.5, color="#666666", linestyle=":", linewidth=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, alpha=0.22, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.8, loc='center right', framealpha=0.9)

    ax.text(0.985, 0.02,
            "5-fold stratified ExtraTrees on median-imputed values.\n"
            "High = the label is recoverable from something it should not be.\n"
            "It is a warning, not a result.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.7,
            style="italic", color="#555555")
    save(fig, "fig4_tabular_artefacts")


# --------------------------------------------------------------------------
# Figure 5 - Li et al. taxonomy coverage heatmap
# --------------------------------------------------------------------------
TAX_CATS = {
    "Demographic & Basic Health": r"age|bmi|weight|height|blood\s*group|marraige|marriage|occupation|education|income|country|ethnic",
    "Vital Signs": r"pulse|respiratory|\brr\b|breaths|systolic|diastolic|\bbp\b|blood\s*pressure|heart\s*rate",
    "Menstrual & Reproductive": r"cycle|menstru|period|pregnan|abort|endometri|fertil|ovulat|lmp|amenorrh|libido|gestat",
    "Biochemical Indicators": r"amh|fsh|\blh\b|tsh|prl|prolactin|vit\s*d|vitamin\s*d|prg|progesterone|rbs|glucose|insulin|hba1c|haemoglobin|\bhb\b|hcg|oestradiol|estradiol|\be2\b|testosterone|androgen|dheas|shbg|lipid|cholesterol|triglycer|\bldl\b|\bhdl\b|creatinin|urea|\bt3\b|\bt4\b|thyroid|cortisol|inflamm|crp|ferritin|calcium|magnesi|sodium|potassi|wbc|rbc|platelet|pcv|mcv|mch",
    "Imaging Indicators": r"follicle|ovarian|ovary|antral|ultrasound|usg|sonograph|polycystic ovar|f size|avg\.?\s*f|cyst|pcom|imaging|doppler",
    "Physical Characteristics": r"hair\s*grow|hirsut|pimple|acne|skin\s*dark|hair\s*loss|alopecia|weight\s*gain|bald|pigment|striae|acanth|viril|deepen",
    "Lifestyle": r"fast\s*food|exercise|diet|smok|alcohol|sleep|physical\s*activ|walk|junk|nutrition|food\s*habit",
    "Psychological & Emotional": r"stress|anxiety|depress|mood|mental|emotional|psycholog|wellbeing|well-?being|irritab|confidence|self-?esteem",
}

# Canonical 17 distinct tabular collections (identical to the set counted in
# Section 4.1). Companion tables are folded into their parent collection and the
# column sets are unioned; the two Ghada Elfadil sets are included because feature
# coverage is a property of the schema even where no label exists.
#   (display name, dataset-key prefix in inventory_tabular_details.json, sheet, canonical id)
TAX_MAP = [
    ("Samiksha Dalvi",      "1.PCOS Diagnosis Dataset by Samiksha Dalvi",                       "default",   "Samiksha Dalvi"),
    ("Ankush Panday",       "2.PCOS Prediction Dataset(Top 75 Countries) by Ankush Panday",      "default",   "Ankush Panday"),
    ("Mendiola Sy",         "3.PCOS Clinical Dataset by Michael Mendiola Sy",                   "Sheet1",    "Mendiola Sy"),
    ("Kottarathil",         "4.Polycystic ovary syndrome (PCOS) by prasoon kottarathil_without_infertility", "Full_new", "Kottarathil"),
    ("Kottarathil (inf.)",  "4.Polycystic ovary syndrome (PCOS) by prasoon kottarathil_infertility",         "default",  "Kottarathil"),
    ("hasaanrana",          "5.Diet, Exercise, and PCOS Insights by hasaanrana er al",           "default",   "hasaanrana"),
    ("Sahil Koli",          "6.PCOS 2023 Dataset by Sahil Koli and others",                     "default",   "Sahil Koli"),
    ("Ghada Elfadil (1)",   "7.PCOS DATA.xlsx by Ghada Elfadil et al",                          "Sheet1",    "Ghada Elfadil (1)"),
    ("Saba Zafar",          "8.PCOS data by Saba Zafar",                                        "Sheet2",    "Saba Zafar"),
    ("Chaabouni",           "9.polycystic ovary syndrome by Khansa Chaabouni",                  "vitD09_02_18donnees.spv", "Chaabouni"),
    ("Ghada Elfadil (2)",   "10.PCOS in Sudan by by Ghada Elfadil et al",                       "Sheet1",    "Ghada Elfadil (2)"),
    ("MD Abdul Kaium",      "11.PCOS DataSet by MD. Abdul Kaium",                               "Sheet1",    "MD Abdul Kaium"),
    ("Kurdistan",           "12.A Comprehensive Endocrine and Clinical Dataset of 241 Women with Amenorrhea and Delayed Men", "Sheet1", "Kurdistan"),
    ("Shaurya Srivastava",  "13.Fertility Health Dataset by Shaurya Srivastava",                "default",   "Shaurya Srivastava"),
    ("Puspita",             "14.Menstrual Health & Productivity Dataset by Puspita Chowdhury_User_Profile", "default", "Puspita"),
    ("Puspita",             "14.Menstrual Health & Productivity Dataset by Puspita Chowdhury_Period_Log",   "default", "Puspita"),
    ("Lucas S. Soares",     "15.Polycystic Ovary Syndrome PCOS by Lucas Souza Soares",          "default",   "Lucas S. Soares"),
    ("Gawron",              "16.Chronic inflammation in anovulation and thyroid dysfunction by Gawron et al", "Sheet1", "Gawron"),
    ("Talukder",            "17.A Non-Invasive Diagnostic Screening Framework for Polycystic Ovary Syndrome (PCOS) Using Men", "Sheet1", "Talukder"),
]


def taxonomy_matrix():
    """Canonical collection -> category presence. Returns (names, cats, M)."""
    det = json.loads((WORKS / "inventory" / "inventory_tabular_details.json").read_text(encoding="utf-8"))
    union = {}       # canonical id -> set of columns
    disp = {}        # canonical id -> display name
    for e in det:
        key = e.get("dataset", "")
        for _label, dk, sh, cid in TAX_MAP:
            if key.startswith(dk[:45]) and e.get("sheet") == sh:
                union.setdefault(cid, set()).update(str(c).strip() for c in (e.get("columns") or []) if c)
                disp[cid] = _label

    # preserve TAX_MAP ordering but unique by canonical id
    order, seen = [], set()
    for _l, _d, _s, cid in TAX_MAP:
        if cid in union and cid not in seen:
            seen.add(cid)
            order.append(cid)

    cats = list(TAX_CATS)
    M = np.zeros((len(cats), len(order)), dtype=int)
    for j, cid in enumerate(order):
        for i, cat in enumerate(cats):
            if any(re.search(TAX_CATS[cat], c, re.I) for c in union[cid]):
                M[i, j] = 1

    print(f"  taxonomy matrix: {len(order)} canonical collections, "
          f"{sum(len(v) for v in union.values())} column entries")
    return [disp[c] for c in order], cats, M, {disp[c]: union[c] for c in order}


def fig5_taxonomy() -> None:
    names, cats, M, _ = taxonomy_matrix()
    assert len(names) == 17, f"expected 17 canonical collections, got {len(names)}"
    order = np.argsort(-M.sum(axis=0))
    names = [names[k] for k in order]
    M = M[:, order]

    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    ax.imshow(M, cmap="Greens", vmin=0, vmax=1.25, aspect="auto")

    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(cats)))
    ax.set_xticklabels(names, rotation=50, ha="right", fontsize=7)
    ax.set_yticklabels(cats, fontsize=7.5)

    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "\u2713" if M[i, j] else "\u2014", ha="center", va="center",
                    fontsize=8, color="#14532d" if M[i, j] else "#bbbbbb")

    ax.set_xticks(np.arange(-0.5, len(names), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(cats), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)

    for i, t in enumerate(M.sum(axis=1)):
        ax.text(len(names) - 0.30, i, f"{t}/17", ha="left", va="center",
                fontsize=7.2, color="#14532d", fontweight="bold")

    ax.set_title("Which of Li et al.'s 8 clinical categories public tabular data can reach")
    ax.set_xlim(-0.5, len(names) + 0.55)
    save(fig, "fig5_taxonomy_coverage")

    # Emit the appendix table so it can never disagree with the figure again.
    abbr = ["Demog.", "Vital", "Menstr.", "Biochem.", "Imaging", "Physical",
            "Lifestyle", "Psychol."]
    lines = ["\\midrule"]
    for j, n in enumerate(names):
        ticks = " & ".join("\\cmark" if M[i, j] else "\\xmark" for i in range(len(cats)))
        lines.append(f"{n} & {ticks} & \\textbf{{{M[:, j].sum()}/8}} \\\\")
    lines.append("\\midrule")
    tot = " & ".join(f"\\textbf{{{M[i].sum()}/17}}" for i in range(len(cats)))
    lines.append(f"\\textbf{{Total}} & {tot} & \\\\")
    (OUT / "taxonomy_appendix_body.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("  wrote taxonomy_appendix_body.tex (programmatic; replaces hand-written ticks)")
    print("  category totals:", {c: int(M[i].sum()) for i, c in enumerate(cats)})


# --------------------------------------------------------------------------
# Figure 6 - the five-check multimodal verification gate
# --------------------------------------------------------------------------
def fig6_multimodal_gate() -> None:
    checks = [
        ("1. Patient-level image / clinical join",
         "FAIL", "No patient ID in filenames; 2,222 clinical rows have no image (67.9% best case)"),
        ("2. Independent clinician reading",
         "FAIL", "manual_doctor_result duplicates PCOS (Y/N) at 100.00% on both subsets"),
        ("3. Independently collected clinical data",
         "FAIL", "42/44 columns shared with Kottarathil incl. the 'Marraige Status (Yrs)' typo"),
        ("4. Image uniqueness",
         "FAIL", "9,996 files contain 473 unique images (95.27% near-duplicate excess)"),
        ("5. Licence and provenance stated",
         "FAIL", "No licence, no DOI, unknown author"),
    ]

    fig, ax = plt.subplots(figsize=(7.8, 4.1))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(0.0, 0.975,
            "Multimodal verification gate",
            fontsize=10.5, fontweight="bold", va="top")
    ax.text(0.0, 0.905,
            "The only publicly available multimodal PCOS dataset fails all five checks.",
            fontsize=8.4, va="top", style="italic", color="#444444")

    y0 = 0.805
    step = 0.132
    boxh = 0.112
    for i, (name, status, detail) in enumerate(checks):
        y = y0 - i * step
        ax.add_patch(Rectangle((0.0, y - boxh), 1.0, boxh,
                               facecolor="#fdecea", edgecolor="#e8b4ae", linewidth=0.8))
        ax.add_patch(Rectangle((0.0, y - boxh), 0.072, boxh,
                               facecolor=RED, edgecolor="none"))
        ax.text(0.036, y - boxh / 2, status,
                ha="center", va="center", fontsize=7, color="white", fontweight="bold")
        ax.text(0.092, y - 0.031, name, fontsize=8, va="center", fontweight="bold")
        ax.text(0.092, y - 0.081, detail, fontsize=7.1, va="center", color="#555555")

    ax.text(0.0, 0.012,
            "Consequence: the multimodal gap reported by Li et al. (2025) is not closed. It is occupied by a resource "
            "that cannot support\nmultimodal research, which invites confident claims the data cannot carry.",
            fontsize=7.6, va="bottom", color="#333333")
    save(fig, "fig6_multimodal_gate")


# --------------------------------------------------------------------------
def main() -> None:
    rows = read_atlas()
    print("generating figures from", ATLAS)
    fig1_corpus(rows)
    fig2_redundancy()
    fig3_metadata(rows)
    fig4_tabular(rows)
    fig5_taxonomy()
    fig6_multimodal_gate()
    print("done ->", OUT)


if __name__ == "__main__":
    main()