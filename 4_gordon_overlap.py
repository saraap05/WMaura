#!/usr/bin/env python3
"""
Lesion + disconnectome overlap with the Gordon functional networks.

Every map is overlapped with the Gordon parcels (Gordon et al., 2016), and the parcels are grouped into
their Gordon communities (Default, Visual, SMhand, ...).

Paths are set in config.py.
Run:  python3 4_gordon_overlap.py

Inputs
  GORDON_ATLAS     Gordon left-hemisphere parcel atlas
  GORDON_PARCELS   Parcels.xlsx: ParcelID -> Hem -> Community
  FREQMAP_DIR      {les,disc}_{aud,olf,gen}_thr60.nii.gz
  MASK_DIR         significant olfactory > rest lesion and disconnectome masks

Metric:
  % of a map's voxels that fall inside each network.  Gordon networks do not overlap each
  other, so no splitting between networks is needed.  Voxels of the map that are outside
  every parcel (white matter, subcortex, right hemisphere - this atlas file is left only)
  are reported as "Not covered by atlas".
"""
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")                       # no display needed in the terminal
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

# ═════════════════════════════════════════════════════════════════════════
#  PATHS
# ═════════════════════════════════════════════════════════════════════════
from config import FREQMAP_DIR as FREQ_DIR, MASK_DIR, GORDON_ATLAS as ATLAS_PATH, GORDON_PARCELS, GORDON_DIR as OUT
os.makedirs(OUT, exist_ok=True)
PARCEL_CANDIDATES = [GORDON_PARCELS]

LESION_CONTRAST = os.path.join(MASK_DIR, "sig_lesion_olf_vs_rest_novol.nii.gz")
DISC_CONTRAST = os.path.join(MASK_DIR, "sig_disc_olf_vs_rest_novol.nii.gz")

GROUPS = ["AUD", "OLF", "GEN"]
LES_MAPS = {g: os.path.join(FREQ_DIR, f"les_{g.lower()}_thr60.nii.gz") for g in GROUPS}
DISC_MAPS = {g: os.path.join(FREQ_DIR, f"disc_{g.lower()}_thr60.nii.gz") for g in GROUPS}

THRESHOLD = 5.0        # networks below this % are pooled into "Others"
NEAR_MM = 4.0          # DISCONNECTOME maps only: a voxel within this distance (mm) of a parcel is
                       # assigned to the nearest parcel (the maps are mostly white matter).
                       # Lesion maps keep strict voxel-in-parcel overlap. Set 0 to turn off.

# ═════════════════════════════════════════════════════════════════════════
#  NETWORK NAMES / COLOURS  (fixed per network so colours match across all graphs)
# ═════════════════════════════════════════════════════════════════════════
UNASSIGNED = "None"    # Gordon parcels with no community (blank in Parcels.xlsx)
NETWORK_ORDER = ["Default", "SMhand", "SMmouth", "Visual", "FrontoParietal", "Auditory",
                 "CinguloParietal", "RetrosplenialTemporal", "CinguloOperc", "DorsalAttn",
                 "VentralAttn", "Salience", UNASSIGNED]
NETWORK_LABEL = {"Default": "Default mode", "SMhand": "Somatomotor hand", "SMmouth": "Somatomotor mouth",
                 "Visual": "Visual", "FrontoParietal": "Fronto-parietal", "Auditory": "Auditory",
                 "CinguloParietal": "Cingulo-parietal", "RetrosplenialTemporal": "Retrosplenial-temporal",
                 "CinguloOperc": "Cingulo-opercular", "DorsalAttn": "Dorsal attention",
                 "VentralAttn": "Ventral attention", "Salience": "Salience",
                 UNASSIGNED: "Unassigned parcels"}

# ═════════════════════════════════════════════════════════════════════════
#  FIGURE STYLE (600 dpi TIF + PDF)
# ═════════════════════════════════════════════════════════════════════════
FONT = "Arial"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [FONT, "Arial", "Carlito", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "text.hinting": "none", "text.hinting_factor": 1,
})
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # silence "Arial not found"

FIG_SCALE = 2.0
S = FIG_SCALE
FINAL_W, FINAL_H = 7.0, 4.5
FIG_SIZE = (FINAL_W * S, FINAL_H * S)
AX_RECT = dict(left=0.105, right=0.47, bottom=0.10, top=0.88)
LEG_X, LEG_TOP = 0.50, 0.88
BAR_W = 0.66
DPI = int(round(600 / S))
SHOW_TITLE = False

TITLE_FS, SUBTITLE_FS = 10 * S, 8 * S
AXLABEL_FS, TICK_FS, GROUP_FS = 9 * S, 8.5 * S, 9 * S
LEG_FS, LEG_TITLE_FS = 8.5 * S, 9 * S
LABEL_FS = 7 * S
LABEL_MIN = 2.7

EPI = {"rose": "#e4b8b4", "salmon": "#ce8080", "crimson": "#a30234", "maroon": "#511d24",
       "peach": "#f1b682", "orange": "#e37c1d", "yellow": "#ffde76", "sage": "#abb47d", "olive": "#67771a",
       "ice": "#a1c5cb", "teal": "#5698a3", "deepteal": "#00545f", "darkteal": "#002f30",
       "paleblue": "#bacfec", "blue": "#0076c0", "navy": "#002157", "plum": "#7a5072"}
# 12 gentle journal colours first, then 2 stronger ones
PALETTE = [EPI[k] for k in ("teal", "salmon", "sage", "plum", "peach", "paleblue", "yellow", "blue",
                            "rose", "ice", "orange", "olive", "deepteal", "crimson")]
OTHERS_COLOR = "#B0B0B0"
UNASSIGNED_COLOR = "#6E6E6E"
DISPLAY_NAMES = {"AUD": "AUD", "OLF": "OLF", "GEN": "Other"}
NC_FACE, NC_STRIPE = "#EEEEEE", "#FFFFFF"
plt.rcParams["hatch.linewidth"] = 0.6 * S
HATCH = "/" * max(1, round(3 / S))
EDGE_LW = 0.6 * S


def text_on(color):
    r, g, b = mcolors.to_rgb(color)
    return "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.62 else "#333333"


def new_figure():
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    fig.subplots_adjust(**AX_RECT)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E6E6E6", linewidth=0.6 * S)
    return fig, ax


def draw_segment(ax, x, bottom, v, kind, color=None):
    """kind: 'solid' | 'others' | 'nc'"""
    if kind == "solid":
        ax.bar(x, v, BAR_W, bottom=bottom, color=color, edgecolor="white", linewidth=EDGE_LW)
        fill = color
    elif kind == "others":
        ax.bar(x, v, BAR_W, bottom=bottom, color=OTHERS_COLOR, edgecolor="white", linewidth=EDGE_LW)
        fill = OTHERS_COLOR
    else:
        ax.bar(x, v, BAR_W, bottom=bottom, facecolor=NC_FACE, edgecolor=NC_STRIPE, hatch=HATCH, linewidth=0)
        fill = NC_FACE
    if v >= LABEL_MIN:
        ax.text(x, bottom + v / 2, f"{v:.1f}%", ha="center", va="center", fontsize=LABEL_FS, color=text_on(fill))


def style_axes(ax, groups, ylabel):
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([DISPLAY_NAMES.get(g, g) for g in groups], fontsize=GROUP_FS, fontweight="bold")
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.tick_params(axis="both", length=0, labelsize=TICK_FS)
    ax.tick_params(axis="x", pad=4 * S)
    ax.set_ylabel(ylabel, fontsize=AXLABEL_FS, labelpad=6 * S)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#7F7F7F")


def patch(color, label, nc=False):
    if nc:
        return mpatches.Patch(facecolor=NC_FACE, edgecolor=NC_STRIPE, hatch=HATCH, label=label)
    return mpatches.Patch(facecolor=color, label=label)


def add_legend(fig, ax, handles, title):
    ax.legend(handles=handles, title=title, loc="upper left", bbox_to_anchor=(LEG_X, LEG_TOP),
              bbox_transform=fig.transFigure, borderaxespad=0, frameon=False, fontsize=LEG_FS,
              title_fontsize=LEG_TITLE_FS, labelspacing=0.35, alignment="left")


def save_figure(fig, path_noext):
    """600 dpi (at final size) LZW TIF + vector PDF"""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=DPI)
    png.seek(0)
    im = Image.open(png).convert("RGB")
    try:
        im.save(path_noext + ".tif", format="TIFF", dpi=(DPI, DPI), compression="tiff_lzw")
    except Exception as e:
        print(f"  LZW unavailable ({e}); using deflate")
        im.save(path_noext + ".tif", format="TIFF", dpi=(DPI, DPI), compression="tiff_adobe_deflate")
    fig.savefig(path_noext + ".pdf", format="pdf")
    fig.savefig(path_noext + ".png", format="png", dpi=100)          # quick-look copy
    print(f"  saved {path_noext}.tif / .pdf / .png")
    plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════
#  LOAD ATLAS + PARCEL TABLE
# ═════════════════════════════════════════════════════════════════════════
def load_parcel_table():
    path = next((p for p in PARCEL_CANDIDATES if os.path.exists(p)), None)
    if path is None:
        sys.exit("Parcels.xlsx not found. Copy it to one of:\n  " + "\n  ".join(PARCEL_CANDIDATES))
    try:
        # keep_default_na=False so the community literally called "None" is not turned into NaN
        tab = pd.read_excel(path, keep_default_na=False)
    except ImportError:
        sys.exit("Reading .xlsx needs openpyxl:  pip install openpyxl")
    tab = tab[["ParcelID", "Hem", "Community"]].copy()
    tab["ParcelID"] = tab["ParcelID"].astype(int)
    tab["Community"] = tab["Community"].astype(str).str.strip().replace({"": UNASSIGNED, "nan": UNASSIGNED})
    print(f"Parcel table: {path}  ({len(tab)} parcels)")
    return tab


def load_map(path, ref_img=None):
    """binary (>0) volume; if the grid differs from ref_img, resample (nearest neighbour)"""
    img = nib.load(path)
    if ref_img is not None and not same_grid(img, ref_img):
        from nibabel.processing import resample_from_to
        img = resample_from_to(img, (ref_img.shape[:3], ref_img.affine), order=0)
    return (np.asarray(img.get_fdata()) > 0).astype(np.uint8)


def same_grid(a, b):
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, atol=1e-3)


def check_inputs(paths):
    missing = [(n, p) for n, p in paths.items() if not os.path.exists(p)]
    for n, p in missing:
        print(f"MISSING  {n:22s} {p}")
    return missing


# ═════════════════════════════════════════════════════════════════════════
#  OVERLAP
# ═════════════════════════════════════════════════════════════════════════
def build_network_volume(atlas_img, ref_img, tab):
    """-> (net_vol, networks, parcel_vol): net_vol[x,y,z] = 1..K network index (0 = outside parcels)"""
    if same_grid(atlas_img, ref_img):
        parcels = np.rint(atlas_img.get_fdata()).astype(int)
    else:
        from nibabel.processing import resample_from_to
        print("NOTE: atlas grid differs from the maps' grid -> atlas resampled to map space "
              "(nearest neighbour).\n"
              f"      atlas {atlas_img.shape[:3]}  maps {ref_img.shape[:3]}")
        parcels = np.rint(resample_from_to(atlas_img, (ref_img.shape[:3], ref_img.affine),
                                           order=0).get_fdata()).astype(int)

    labels = sorted(int(v) for v in np.unique(parcels) if v > 0)
    known = set(tab["ParcelID"])
    unknown = [v for v in labels if v not in known]
    print(f"Atlas: {len(labels)} parcel labels (min {min(labels)}, max {max(labels)}), "
          f"{int((parcels > 0).sum())} voxels")
    if unknown:
        print(f"WARNING: {len(unknown)} atlas labels are not in Parcels.xlsx (ignored): {unknown[:15]}")
        sys.exit("Atlas labels do not match ParcelID in Parcels.xlsx - check the atlas file / numbering.")
    in_atlas = tab[tab["ParcelID"].isin(labels)]
    print("Hemispheres present in atlas:", dict(in_atlas["Hem"].value_counts()))

    present = list(in_atlas["Community"].unique())
    networks = [n for n in NETWORK_ORDER if n in present] + sorted(n for n in present if n not in NETWORK_ORDER)
    idx = {n: i + 1 for i, n in enumerate(networks)}
    lut = np.zeros(parcels.max() + 1, dtype=int)
    for pid, comm in zip(in_atlas["ParcelID"], in_atlas["Community"]):
        lut[pid] = idx[comm]
    return lut[parcels], networks, parcels, lut


def nearest_parcel_volumes(parcel_vol, lut, affine, max_mm):
    """each voxel within max_mm of a parcel takes the label of its nearest parcel voxel"""
    from scipy.ndimage import distance_transform_edt
    vs = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    dist, idx = distance_transform_edt(parcel_vol == 0, sampling=vs, return_indices=True)
    near = parcel_vol[tuple(idx)]
    near[dist > max_mm] = 0
    print(f"Nearest-parcel assignment within {max_mm:g} mm: parcel voxels {int((parcel_vol > 0).sum())} "
          f"-> {int((near > 0).sum())}")
    return lut[near], near


def overlap_table(name, binmap, net_vol, networks, parcel_vol, tab):
    """one row per network (network table) and per parcel (parcel table) for one map"""
    Nd = int(binmap.sum())
    if Nd == 0:
        print(f"WARNING: {name} is empty")
        return None, None, 100.0
    K = len(networks)
    in_map = net_vol[binmap > 0]
    inter = np.bincount(in_map, minlength=K + 1)
    Nt = np.bincount(net_vol[net_vol > 0], minlength=K + 1)
    rows = [{"map": name, "network": n, "Nd": Nd, "Nt": int(Nt[i + 1]), "intersection": int(inter[i + 1]),
             "pct_map_in_network": round(100 * inter[i + 1] / Nd, 2),
             "pct_network_covered": round(100 * inter[i + 1] / Nt[i + 1], 2) if Nt[i + 1] else 0.0}
            for i, n in enumerate(networks)]
    nc = round(100 * inter[0] / Nd, 2)
    rows.append({"map": name, "network": "Not covered by atlas", "Nd": Nd, "Nt": np.nan,
                 "intersection": int(inter[0]), "pct_map_in_network": nc, "pct_network_covered": np.nan})

    pin = parcel_vol[binmap > 0]
    pcount = np.bincount(pin[pin > 0], minlength=parcel_vol.max() + 1)
    ptot = np.bincount(parcel_vol[parcel_vol > 0], minlength=parcel_vol.max() + 1)
    prow = []
    for pid in np.nonzero(pcount)[0]:
        r = tab[tab["ParcelID"] == pid].iloc[0]
        prow.append({"map": name, "ParcelID": int(pid), "Hem": r["Hem"], "network": r["Community"],
                     "Nd": Nd, "Nt": int(ptot[pid]), "intersection": int(pcount[pid]),
                     "pct_map_in_parcel": round(100 * pcount[pid] / Nd, 2),
                     "pct_parcel_covered": round(100 * pcount[pid] / ptot[pid], 2)})
    return pd.DataFrame(rows), pd.DataFrame(prow), nc


def summarise(net_df):
    """-> list of (display name, %) >= THRESHOLD sorted, Others, Not covered (sums to 100)"""
    nets = net_df[net_df["network"] != "Not covered by atlas"].set_index("network")["pct_map_in_network"]
    nc = float(net_df.loc[net_df["network"] == "Not covered by atlas", "pct_map_in_network"].iloc[0])
    big = nets[nets >= THRESHOLD].sort_values(ascending=False)
    others = float(nets[nets < THRESHOLD].sum())
    return [(n, float(v)) for n, v in big.items()], others, nc


# ═════════════════════════════════════════════════════════════════════════
#  GRAPHS
# ═════════════════════════════════════════════════════════════════════════
def network_colors(networks):
    cols, spare = {}, iter(PALETTE[len(NETWORK_ORDER) - 1:] * 3)
    for n in networks:
        if n == UNASSIGNED:
            cols[n] = UNASSIGNED_COLOR
        elif n in NETWORK_ORDER:
            cols[n] = PALETTE[NETWORK_ORDER.index(n)]
        else:
            cols[n] = next(spare)
    return cols


def lab(n):
    return NETWORK_LABEL.get(n, n)


def plot_groups(summ, colors, ylabel, legend_title, out_noext):
    """summ[g] = (big, others, nc). One stacked bar per seizure group."""
    order = {}
    for g in GROUPS:
        for n, v in summ[g][0]:
            order[n] = max(order.get(n, 0), v)
    names = sorted(order, key=lambda n: order[n], reverse=True)

    fig, ax = new_figure()
    for xi, g in enumerate(GROUPS):
        big, others, nc = summ[g]
        bottom = 0.0
        for n, v in big:
            draw_segment(ax, xi, bottom, v, "solid", colors[n]); bottom += v
        if others > 0:
            draw_segment(ax, xi, bottom, others, "others"); bottom += others
        if nc > 0:
            draw_segment(ax, xi, bottom, nc, "nc")
    style_axes(ax, GROUPS, ylabel)
    handles = [patch(colors[n], lab(n)) for n in names]
    handles += [patch(OTHERS_COLOR, f"Others (<{int(THRESHOLD)}% each)"), patch(None, "Not covered by atlas", nc=True)]
    add_legend(fig, ax, handles, legend_title)
    save_figure(fig, out_noext)


def plot_contrast(les, disc, colors, out_noext):
    """two bars (lesion contrast, disconnectome contrast), one shared network legend"""
    fig = plt.figure(figsize=FIG_SIZE)
    L, R, B, T = AX_RECT["left"], AX_RECT["right"], AX_RECT["bottom"], AX_RECT["top"]
    gap = 0.03
    w = (R - L - gap) / 2
    ax1 = fig.add_axes([L, B, w, T - B])
    ax2 = fig.add_axes([L + w + gap, B, w, T - B], sharey=ax1)
    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#E6E6E6", linewidth=0.6)
    names = []
    for ax, (big, others, nc) in ((ax1, les), (ax2, disc)):
        bottom = 0.0
        for n, v in big:
            draw_segment(ax, 0, bottom, v, "solid", colors[n]); bottom += v
            if n not in names:
                names.append(n)
        if others > 0:
            draw_segment(ax, 0, bottom, others, "others"); bottom += others
        if nc > 0:
            draw_segment(ax, 0, bottom, nc, "nc")
    style_axes(ax1, ["Lesion\ncontrast"], "Percentage of contrast map (%)")
    style_axes(ax2, ["Disconnectome\ncontrast"], "")
    ax2.tick_params(axis="y", labelleft=False)
    names.sort(key=lambda n: -max(dict(les[0]).get(n, 0), dict(disc[0]).get(n, 0)))
    handles = [patch(colors[n], lab(n)) for n in names]
    handles += [patch(OTHERS_COLOR, f"Others (<{int(THRESHOLD)}% each)"), patch(None, "Not covered by atlas", nc=True)]
    add_legend(fig, ax2, handles, "Gordon networks")
    save_figure(fig, out_noext)


# ═════════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════════
def main():
    print("Output folder:", OUT)
    inputs = {"atlas": ATLAS_PATH, **{f"les_{g}": p for g, p in LES_MAPS.items()},
              **{f"disc_{g}": p for g, p in DISC_MAPS.items()}}
    if check_inputs(inputs):
        sys.exit("Fix the MISSING paths above and rerun.")
    have_contrast = not check_inputs({"lesion contrast": LESION_CONTRAST, "disc contrast": DISC_CONTRAST})
    if not have_contrast:
        print("-> contrast graph will be skipped\n")

    tab = load_parcel_table()
    ref_img = nib.load(DISC_MAPS["AUD"])
    net_vol, networks, parcel_vol, lut = build_network_volume(nib.load(ATLAS_PATH), ref_img, tab)
    colors = network_colors(networks)
    if NEAR_MM > 0:
        net_near, parcel_near = nearest_parcel_volumes(parcel_vol, lut, ref_img.affine, NEAR_MM)
    else:
        net_near, parcel_near = net_vol, parcel_vol
    print("Networks:", ", ".join(networks), "\n")

    all_maps = {f"les_{g.lower()}": LES_MAPS[g] for g in GROUPS}
    all_maps.update({f"disc_{g.lower()}": DISC_MAPS[g] for g in GROUPS})
    if have_contrast:
        all_maps["les_contrast"] = LESION_CONTRAST
        all_maps["disc_contrast"] = DISC_CONTRAST

    net_tabs, parcel_tabs = {}, []
    for name, path in all_maps.items():
        binmap = load_map(path, ref_img)
        near = name.startswith("disc")
        ndf, pdf_, nc = overlap_table(name, binmap, net_near if near else net_vol, networks,
                                      parcel_near if near else parcel_vol, tab)
        if ndf is None:
            continue
        ndf["assignment"] = f"nearest parcel <= {NEAR_MM:g} mm" if near else "strict (inside parcel)"
        pdf_["assignment"] = ndf["assignment"].iloc[0]
        net_tabs[name] = ndf
        parcel_tabs.append(pdf_)
        top = ndf[ndf.network != "Not covered by atlas"].sort_values("pct_map_in_network", ascending=False).head(3)
        print(f"{name:14s} [{ndf['assignment'].iloc[0]}] voxels {int(binmap.sum()):7d} | not covered {nc:5.1f}% | top: " +
              ", ".join(f"{lab(r.network)} {r.pct_map_in_network:.1f}%" for r in top.itertuples()))

    pd.concat(net_tabs.values()).to_csv(os.path.join(OUT, "gordon_network_overlap_all_maps.csv"), index=False)
    pd.concat(parcel_tabs).to_csv(os.path.join(OUT, "gordon_parcel_overlap_all_maps.csv"), index=False)
    wide = (pd.concat(net_tabs.values()).pivot(index="network", columns="map", values="pct_map_in_network"))
    print("\n% of each map inside each network:\n", wide.round(1).to_string())

    print("\nGraphs:")
    for kind, ylabel, title, fname in (
            ("disc", "Fractional overlap (%)", "Gordon networks", "gordon_disconnectome_overlap_by_group"),
            ("les", "Lesion-map overlap (%)", "Gordon networks", "gordon_lesion_overlap_by_group")):
        summ = {g: summarise(net_tabs[f"{kind}_{g.lower()}"]) for g in GROUPS if f"{kind}_{g.lower()}" in net_tabs}
        if len(summ) == len(GROUPS):
            plot_groups(summ, colors, ylabel, title, os.path.join(OUT, fname))
    if "les_contrast" in net_tabs and "disc_contrast" in net_tabs:
        plot_contrast(summarise(net_tabs["les_contrast"]), summarise(net_tabs["disc_contrast"]), colors,
                      os.path.join(OUT, "gordon_significant_contrast_maps"))
    print("\nDone. Everything is in", OUT)


if __name__ == "__main__":
    main()
