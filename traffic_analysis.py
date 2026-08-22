import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from itertools import groupby
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import gaussian_kde

from traffic_model import (
    V_MAX, P_ACC, CAR_GAP, MA_WINDOW, ROAD_CELLS_DEFAULT, RANDOM_SEED, CAR_LEN_M,
    make_path, NaSchNetwork, run_headless,
)

# ==========================================
# Analysis parameters
# ==========================================
STEPS       = 2000
CELLS       = 500
MAX_V       = 30.0
GAP         = 5
RUNS        = 10
WARMUP      = 3000
INTERACTIVE = False  # overridden by --interactive flag


test_models = ["default", "timegap 1.5", "timegap 2", "timegap 2.5", "center 0.25"]
DEFAULT_RUNS = 10
COLORS = {
    "default":      "gray",
    "timegap 1.5":  "#74c476",
    "timegap 2":    "steelblue",
    "timegap 2.5":  "#9467bd",
    "center 0.25":  "#F4A020",  # warm amber — distinct from red timegap 2.5
}

PRECOMPUTED_PATH = None  # set per-worker via initializer



def _worker_init():
    global PRECOMPUTED_PATH
    PRECOMPUTED_PATH = make_path(CELLS)


def _single_run(args):
    model, penetration, run = args
    seed = None if RANDOM_SEED is None else RANDOM_SEED + run
    sim_mode = "default" if model == "_pen0" else model
    collect = sim_mode.startswith("center")
    d = run_headless(WARMUP + STEPS, MAX_V, GAP, penetration / 100, CELLS,
                     output_file=None, save=False, mode=sim_mode,
                     precomputed_path=PRECOMPUTED_PATH, seed=seed,
                     collect_gaps=collect, gap_warmup=WARMUP,
                     collect_accs=True)
    v_stable = d["avg_velocity"][WARMUP:]
    s_stable = d["std_dev"][WARMUP:]
    a_stable = d["avg_accel"][WARMUP:]
    f_stable = d["fuel_proxy"][WARMUP:]
    gaps = d.get("gaps") if collect else None
    acc_samples = d.get("acc_samples")
    return model, penetration, run, np.mean(v_stable), np.mean(s_stable), np.mean(a_stable), np.mean(f_stable), gaps, acc_samples


CACHE_FILE      = "traffic_cache.csv"
CACHE_GAPS_FILE = "traffic_cache_gaps.npz"
CACHE_ACCS_FILE = "traffic_cache_accs.npz"

def _npz_key(m, pen=None):
    key = m.replace(" ", "_").replace(".", "p")
    return key if pen is None else f"{key}_p{pen}"

def _load_cache():
    if not os.path.exists(CACHE_FILE):
        return None, None, None
    results = []
    with open(CACHE_FILE, newline='') as f:
        for row in csv.DictReader(f):
            results.append((row["model"], int(row["penetration"]),
                            float(row["avg_v"]), float(row["avg_s"]),
                            float(row.get("avg_a", 0.0)), float(row.get("avg_f", 0.0)),
                            float(row.get("ci_v", 0.0)), float(row.get("ci_s", 0.0)),
                            float(row.get("ci_a", 0.0)), float(row.get("ci_f", 0.0))))
    gaps = None
    if os.path.exists(CACHE_GAPS_FILE):
        npz = np.load(CACHE_GAPS_FILE, allow_pickle=True)
        models = list(npz["_models"])
        gaps = {m: npz[_npz_key(m)] for m in models}
    accs = None
    if os.path.exists(CACHE_ACCS_FILE):
        npz = np.load(CACHE_ACCS_FILE, allow_pickle=True)
        if "_keys" in npz:
            accs = {}
            for k in npz["_keys"]:
                m, pen = k.rsplit("|", 1)
                accs[(m, int(pen))] = npz[_npz_key(m, int(pen))]
    print(f"Loaded cache from {CACHE_FILE}")
    return results, gaps, accs

def _ci95(arr):
    n = len(arr)
    return 1.96 * float(np.std(arr, ddof=1)) / np.sqrt(n) if n > 1 else 0.0

def _save_cache(all_results, center_gaps, model_accs):
    with open(CACHE_FILE, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=["model", "penetration", "avg_v", "avg_s", "avg_a", "avg_f",
                                          "ci_v", "ci_s", "ci_a", "ci_f"])
        w.writeheader()
        grouped = {}
        for model, pen, _run, v, s, a, f, *_ in all_results:
            grouped.setdefault((model, pen), []).append((v, s, a, f))
        for (model, pen), runs in sorted(grouped.items()):
            vs, ss, as_, fs = zip(*runs)
            w.writerow({"model": model, "penetration": pen,
                        "avg_v": np.mean(vs), "avg_s": np.mean(ss),
                        "avg_a": np.mean(as_), "avg_f": np.mean(fs),
                        "ci_v": _ci95(vs), "ci_s": _ci95(ss),
                        "ci_a": _ci95(as_), "ci_f": _ci95(fs)})
    if center_gaps:
        payload = {_npz_key(m): np.concatenate(arrs).astype(np.float32) for m, arrs in center_gaps.items()}
        payload["_models"] = np.array(list(center_gaps.keys()))
        np.savez_compressed(CACHE_GAPS_FILE, **payload)
    if model_accs:
        payload = {}
        valid_keys = []
        for (m, pen), arrs in model_accs.items():
            flat = [a.ravel() for a in arrs if isinstance(a, np.ndarray) and a.ndim >= 1 and len(a) > 0]
            if flat:
                payload[_npz_key(m, pen)] = np.concatenate(flat).astype(np.float32)
                valid_keys.append(f"{m}|{pen}")
        if valid_keys:
            payload["_keys"] = np.array(valid_keys)
            np.savez_compressed(CACHE_ACCS_FILE, **payload)
    print(f"Saved cache to {CACHE_FILE}")


if __name__ == "__main__":
    import argparse
    _parser = argparse.ArgumentParser()
    _parser.add_argument("-i", "--interactive", action="store_true", help="show interactive plots with hover tooltips")
    _parser.add_argument("-o", "--overwrite",   action="store_true", help="ignore cache and re-run all simulations")
    _parser.add_argument("-r", "--runs",        type=int, default=None, help=f"number of runs per (model, penetration) point (default: {DEFAULT_RUNS})")
    _parser.add_argument("-s", "--seed",        type=int, default=None, help="random seed (default: from traffic_model.RANDOM_SEED)")
    _parser.add_argument("--fun",               action="store_true", help="output a simplified, plain-English velocity chart for general audiences")
    _args = _parser.parse_args()
    INTERACTIVE = _args.interactive
    FUN = _args.fun
    if _args.runs is not None:
        RUNS = _args.runs
    if _args.seed is not None:
        import traffic_model as _tm
        _tm.RANDOM_SEED = _args.seed

    if _args.overwrite:
        cached_results = cached_gaps = cached_accs = None
        center_gaps = {}
        model_accs  = {}
    else:
        cached_results, cached_gaps, cached_accs = _load_cache()
    center_gaps = cached_gaps if cached_gaps is not None else {}
    model_accs  = cached_accs  if cached_accs  is not None else {}

    if cached_results is not None:
        all_results = [(m, p, 0, v, s, a, f, None, None) for m, p, v, s, a, f, *_ in cached_results]
    else:
        non_default = [m for m in test_models if m != "default"]
        # pen=0: all models identical — run once, copy to all
        # default: penetration has no effect — run at pen=0 only
        all_tasks = (
            [("default", 0, run) for run in range(RUNS)] +
            [("_pen0", 0, run) for run in range(RUNS)] +
            [(model, pen, run) for model in non_default
             for pen in range(5, 105, 5) for run in range(RUNS)]
        )

        total      = len(all_tasks)
        n_workers  = os.cpu_count() or 1
        chunksize  = max(1, total // (n_workers * 4))
        all_results = []
        pen0_results = []
        center_gaps = {}
        model_accs  = {}
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as pool:
            for n, result in enumerate(pool.map(_single_run, all_tasks, chunksize=chunksize), 1):
                model, penetration, run, v, s, a, f, gaps, acc_samples = result
                if model == "_pen0":
                    pen0_results.append((run, v, s, a, f, acc_samples))
                else:
                    all_results.append(result)
                if gaps is not None:
                    center_gaps.setdefault(model, []).append(gaps)
                if model != "_pen0" and acc_samples is not None:
                    model_accs.setdefault((model, penetration), []).append(acc_samples)
                print(f"  {n}/{total}  [{model}] pen={penetration}% run={run}")

        # share pen=0 result across all non-default models
        for run, v, s, a, f, acc_samples in pen0_results:
            for m in non_default:
                all_results.append((m, 0, run, v, s, a, f, None, None))
                if acc_samples is not None:
                    model_accs.setdefault((m, 0), []).append(acc_samples)
            if acc_samples is not None:
                model_accs.setdefault(("default", 0), []).append(acc_samples)

        _save_cache(all_results, center_gaps, model_accs)

    all_results.sort(key=lambda x: (x[0], x[1]))
    raw = {
        key: (
            np.array([r[3] for r in grp]),
            np.array([r[4] for r in grp]),
            np.array([r[5] for r in grp]),
            np.array([r[6] for r in grp]),
        )
        for key, grp in ((k, list(g)) for k, g in groupby(all_results, key=lambda x: (x[0], x[1])))
    }

    MS_TO_MPH = 1.0

    def ci95(arr, scale=1.0):
        if len(arr) < 2:
            return 0.0
        return 1.96 * float(np.std(arr, ddof=1)) / np.sqrt(len(arr)) * scale

    plot_data = {
        model: {
            "pen":    (pens := sorted(p for (m, p) in raw if m == model)),
            "vel":    [float(np.mean(raw[(model, p)][0])) * MS_TO_MPH for p in pens],
            "vel_ci": [ci95(raw[(model, p)][0], MS_TO_MPH) for p in pens],
            "std":    [float(np.mean(raw[(model, p)][1])) * MS_TO_MPH for p in pens],
            "std_ci": [ci95(raw[(model, p)][1], MS_TO_MPH) for p in pens],
            "fuel":   [float(np.mean(raw[(model, p)][3])) for p in pens],
            "fuel_ci":[ci95(raw[(model, p)][3]) for p in pens],
        }
        for model in test_models
    }

    if cached_results is not None and len(cached_results[0]) >= 10:
        ci_lookup = {(m, p): (ci_v, ci_s, ci_f)
                     for m, p, _v, _s, _a, _f, ci_v, ci_s, _ci_a, ci_f in cached_results}
        for model in test_models:
            pens = plot_data[model]["pen"]
            plot_data[model]["vel_ci"]  = [ci_lookup.get((model, p), (0,0,0))[0] * MS_TO_MPH for p in pens]
            plot_data[model]["std_ci"]  = [ci_lookup.get((model, p), (0,0,0))[1] * MS_TO_MPH for p in pens]
            plot_data[model]["fuel_ci"] = [ci_lookup.get((model, p), (0,0,0))[2]              for p in pens]

    x_span = [0, 100]

    plt.rcParams.update({
        "axes.grid":          False,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "font.size":          10,
        "font.family":        "serif",
        "font.serif":         ["Palatino Linotype", "Palatino", "Georgia", "Times New Roman", "DejaVu Serif"],
    })

    DISPLAY_NAMES = {
        "default":    "No ACC",
        "timegap 1.5": "Timegap 1.5",
        "timegap 2":   "Timegap 2",
        "timegap 2.5": "Timegap 2.5",
        "center 0.25": "Center",
    }

    def _pen_plot(axis, key, ci_key, ylabel, title, baseline=None):
        label_targets = []  # (y_value, color, text) — collected for nudge pass
        for model in test_models:
            pen  = plot_data[model]["pen"]
            vals = np.array(plot_data[model][key])
            cis  = np.array(plot_data[model][ci_key])
            c    = COLORS[model]
            if model == "default":
                axis.axhline(vals[0], color=c, linestyle='--', linewidth=1.2, zorder=2,
                             gid=DISPLAY_NAMES[model])
                label_targets.append((vals[0], c, DISPLAY_NAMES[model]))
            else:
                axis.plot(pen, vals, linewidth=1.8, color=c, gid=DISPLAY_NAMES[model])
                axis.fill_between(pen, vals - cis, vals + cis, color=c, alpha=0.1)  # 95% CI band
                label_targets.append((vals[-1], c, DISPLAY_NAMES[model]))

        # labels at right edge, vertically nudged to avoid overlap
        label_info = []
        for model in test_models:
            vals = np.array(plot_data[model][key])
            y_pos = vals[0] if model == "default" else vals[-1]
            label_info.append((y_pos, COLORS[model], DISPLAY_NAMES[model]))
        label_info.sort(key=lambda t: t[0])
        ax_lo, ax_hi = axis.get_ylim()
        # compute label height in data units so nudge separates boxes, not just points
        fig_h_pt  = axis.get_figure().get_size_inches()[1] * 72
        ax_h_frac = axis.get_position().height
        ax_h_data = ax_hi - ax_lo
        pt_per_data = (fig_h_pt * ax_h_frac) / max(ax_h_data, 1e-9)
        label_h_data = (8.5 * 1.6) / pt_per_data   # fontsize * line-height factor
        min_gap = max(label_h_data, ax_h_data * 0.03, 0.001)
        padding = min_gap * len(label_info) * 0.6
        axis.set_ylim(ax_lo - padding, ax_hi + padding)
        ax_lo, ax_hi = axis.get_ylim()
        for _ in range(80):
            for i in range(1, len(label_info)):
                if label_info[i][0] - label_info[i - 1][0] < min_gap:
                    label_info[i] = (label_info[i - 1][0] + min_gap, label_info[i][1], label_info[i][2])
            for i in range(len(label_info) - 2, -1, -1):
                if label_info[i + 1][0] - label_info[i][0] < min_gap:
                    label_info[i] = (label_info[i + 1][0] - min_gap, label_info[i][1], label_info[i][2])
        label_info = [(max(ax_lo, min(ax_hi, y)), c, name) for y, c, name in label_info]
        for y_pos, c, name in label_info:
            axis.text(95, y_pos, name,
                      color=c, fontsize=8.5, ha="right", va="center",
                      clip_on=True,
                      bbox=dict(boxstyle="square,pad=0.15", fc="white", ec=c, alpha=1.0, linewidth=0.6))

        axis.set_xlabel("ACC Penetration (%)", labelpad=6)
        axis.set_ylabel(ylabel, labelpad=6)
        axis.set_xlim(0, 100)
        axis.spines["left"].set_color("lightgray")
        axis.spines["bottom"].set_color("lightgray")
        axis.spines["right"].set_color("lightgray")
        axis.spines["right"].set_visible(True)
        axis.tick_params(colors="gray", length=3)
        axis.yaxis.label.set_color("gray")
        axis.xaxis.label.set_color("gray")

        if baseline is not None:
            ax_r = axis.twinx()
            ymin, ymax = axis.get_ylim()
            ax_r.set_ylim(
                (ymin - baseline) / abs(baseline) * 100,
                (ymax - baseline) / abs(baseline) * 100,
            )
            ax_r.set_ylabel("% change vs No ACC", labelpad=8, fontsize=9)
            ax_r.spines["right"].set_color("lightgray")
            ax_r.spines["top"].set_visible(False)
            ax_r.yaxis.set_major_locator(plt.MultipleLocator(10))
            ax_r.yaxis.set_minor_locator(plt.MultipleLocator(5))
            ax_r.tick_params(which="major", colors="gray", length=4)
            ax_r.tick_params(which="minor", colors="lightgray", length=2)
            ax_r.yaxis.label.set_color("gray")
            # mark zero (= baseline) with a faint tick label emphasis
            ax_r.axhline(0, color="lightgray", linewidth=0.6, linestyle=":", zorder=0)

    import subprocess

    _saved_pngs = []

    def _savefig(fig, name, baseline=None, tight=True):
        path = f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight" if tight else None)
        if not INTERACTIVE:
            plt.close(fig)
        _saved_pngs.append((fig, path, baseline))

    # ── Line plots: velocity, std dev, fuel proxy ──────────────────────────────
    def _finalize(fig, subtitle=None):
        fig.subplots_adjust(right=0.82)

    _def_vel  = plot_data["default"]["vel"][0]
    _def_std  = plot_data["default"]["std"][0]
    _def_fuel = plot_data["default"]["fuel"][0]

    if not FUN:
        fig_v, ax_v = plt.subplots(figsize=(8, 6))
        _pen_plot(ax_v, "vel", "vel_ci", "Avg Speed (m/s)", "More ACC → faster average traffic", baseline=_def_vel)
        _finalize(fig_v)
        _savefig(fig_v, "plot_avg_velocity", baseline=_def_vel)

        fig_s, ax_s = plt.subplots(figsize=(8, 6))
        _pen_plot(ax_s, "std", "std_ci", "Speed Std Dev (m/s)", "More ACC → smoother, more uniform speeds", baseline=_def_std)
        _finalize(fig_s)
        _savefig(fig_s, "plot_std_dev", baseline=_def_std)

        fig4, ax4 = plt.subplots(figsize=(8, 6))
        _pen_plot(ax4, "fuel", "fuel_ci", "Fuel Waste Proxy (avg positive accel, m/s²)", "More ACC → less stop-start re-acceleration", baseline=_def_fuel)
        _finalize(fig4)
        _savefig(fig4, "plot_fuel_proxy", baseline=_def_fuel)

    # ── Butterfly ridgeline: ACC car acceleration distribution ─────────────────
    # Each row = one penetration level (0% at bottom, 100% at top)
    # Left panel = timegap 2 (Blues colormap), right = center 0.25 (Oranges)
    # Darker color = higher penetration
    # Dashed gray line on every row = default (no ACC) reference

    TARGET_PENS = list(range(5, 105, 5))   # penetration levels with ACC data (5–100%)
    ACCEL_CLIP  = (-2.0,2.0)              # x-axis clip (m/s²) — trim outlier tails
    KDE_BW      = 0.1                      # KDE bandwidth — increase to smooth, decrease to sharpen
    KDE_HEIGHT  = 20.0                      # ridge peak height in y-axis units — increase for more overlap
    ROW_STEP    = 0.5                      # vertical spacing between rows — decrease to compress

    if model_accs and not FUN:
        rng3 = np.random.default_rng(RANDOM_SEED)

        def _get_arrs(m, pen):
            v = model_accs.get((m, pen))
            if v is None:
                return []
            arrs = [v] if isinstance(v, np.ndarray) else list(v)
            return [a.ravel() for a in arrs if isinstance(a, np.ndarray) and a.ndim >= 1 and len(a) > 0]

        default_arrs = _get_arrs("default", 0)
        from matplotlib import cm as _cm
        butterfly_pairs = [
            ("timegap 1.5", "center 0.25", _cm.Greens, _cm.Oranges, "plot_accel_dist_tg15"),
            ("timegap 2",   "center 0.25", _cm.Blues,  _cm.Oranges, "plot_accel_dist_tg2"),
        ]

        xs       = np.linspace(ACCEL_CLIP[0], ACCEL_CLIP[1], 500)
        row_pens = [0] + TARGET_PENS
        n_pens   = len(row_pens)

        def_kde = None
        if default_arrs:
            def_vals = np.concatenate(default_arrs)
            if len(def_vals) > 20_000:
                def_vals = rng3.choice(def_vals, 20_000, replace=False)
            def_kde = gaussian_kde(def_vals, bw_method=KDE_BW)

        # precompute KDEs for all models that appear in any pair
        all_pair_models = {m for p in butterfly_pairs for m in (p[0], p[1])}
        kde_cache = {}
        for model in all_pair_models:
            for pen in TARGET_PENS:
                arrs = _get_arrs(model, pen)
                if arrs:
                    v = np.concatenate(arrs)
                    if len(v) > 20_000:
                        v = rng3.choice(v, 20_000, replace=False)
                    kde_cache[(model, pen)] = (gaussian_kde(v, bw_method=KDE_BW), v)

        if not kde_cache:
            butterfly_pairs = []

        global_max = max((k(xs).max() for k, _ in kde_cache.values()), default=1.0)
        if def_kde is not None:
            global_max = max(global_max, def_kde(xs).max())

        DISPLAY_NAMES_RIDGE = {
            "timegap 1.5": "Timegap 1.5", "timegap 2": "Timegap 2", "center 0.25": "Center"
        }
        all_row_pos = [i * ROW_STEP for i in range(n_pens)]
        label_pos   = [i * ROW_STEP for i, p in enumerate(row_pens) if p % 20 == 0]
        label_texts = [f"{row_pens[i]}%" for i, p in enumerate(row_pens) if p % 20 == 0]

        def _draw_ridge_panel(ax, model, cmap):
            ax.set_xlim(ACCEL_CLIP)
            ax.set_ylim(-0.5, (n_pens - 1) * ROW_STEP + 4.0)
            ax.grid(False)
            ax.axvline(0, color="lightgrey", linewidth=0.8, linestyle="--", zorder=0)
            for spine in ["top", "right", "left"]:
                ax.spines[spine].set_visible(False)
            ax.set_xlabel("Acceleration (m/s²)", fontsize=10)
            ax.set_title(DISPLAY_NAMES_RIDGE.get(model, model), color=cmap(0.75), fontsize=11)
            for row_i, pen in enumerate(row_pens):
                color_frac = 0.25 + 0.7 * (row_i / max(n_pens - 1, 1))
                color    = cmap(color_frac)
                baseline = row_i * ROW_STEP
                z = n_pens - row_i
                if pen == 0:
                    if def_kde is not None:
                        y_def = def_kde(xs) / global_max * KDE_HEIGHT + baseline
                        ax.fill_between(xs, baseline, y_def, color="lightgray", alpha=0.7, zorder=z, linewidth=0)
                        ax.plot(xs, y_def, color="white", linewidth=1.8, zorder=z + 0.1)
                        ax.plot(xs, y_def, color="dimgray", linewidth=0.9, zorder=z + 0.2)
                else:
                    if (model, pen) in kde_cache:
                        kde_fn, _ = kde_cache[(model, pen)]
                        y = kde_fn(xs) / global_max * KDE_HEIGHT + baseline
                        ax.fill_between(xs, baseline, y, color=color, alpha=1, zorder=z, linewidth=0)
                        ax.plot(xs, y, color="white", linewidth=0.4, zorder=z + 0.1)
                    if def_kde is not None:
                        y_def = def_kde(xs) / global_max * KDE_HEIGHT + baseline
                        ax.plot(xs, y_def, color="dimgray", linewidth=0.8,
                                linestyle="--", alpha=0.45, zorder=z + 0.3)

        for m_left, m_right, cmap_left, cmap_right, fname in butterfly_pairs:
            if not any(_get_arrs(m_left, p) for p in TARGET_PENS):
                continue
            fig3, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
            fig3.subplots_adjust(wspace=0)
            _draw_ridge_panel(ax_left,  m_left,  cmap_left)
            _draw_ridge_panel(ax_right, m_right, cmap_right)
            ax_left.invert_xaxis()

            fig3.canvas.draw()
            x_center = ax_left.get_position().x1
            fig3.add_artist(plt.Line2D([x_center, x_center], [0.12, 0.88],
                            transform=fig3.transFigure, color="lightgray", linewidth=1, zorder=10))

            ax_right.yaxis.tick_left()
            ax_right.set_yticks(label_pos)
            ax_right.set_yticklabels(label_texts, fontsize=8)
            ax_right.tick_params(axis="y", left=True, length=4, color="gray")
            ax_left.yaxis.tick_left()
            ax_left.set_yticks(all_row_pos)
            ax_left.set_yticklabels([])
            ax_left.tick_params(axis="y", left=True, length=3, color="lightgray")
            ax_right.tick_params(axis="y", right=True, length=3, color="lightgray")
            ax_right.yaxis.set_tick_params(which="major", right=True)

            fig3.subplots_adjust(top=0.88, bottom=0.12)
            _savefig(fig3, fname)

    # ── Time gap distribution (center ACC models only) ─────────────────────────
    if center_gaps and not FUN:
        center_models = [m for m in test_models if m.startswith("center") and m in center_gaps]
        xs  = np.linspace(0, 15, 500)
        rng = np.random.default_rng(RANDOM_SEED)
        fig2, axes2 = plt.subplots(len(center_models), 1, figsize=(8, 6), sharex=True)
        if len(center_models) == 1:
            axes2 = [axes2]
        for ax2, m in zip(axes2, center_models):
            gaps    = center_gaps[m] if isinstance(center_gaps[m], np.ndarray) else np.concatenate(center_gaps[m])
            clipped = gaps[(gaps >= 0) & (gaps <= 15)]
            if len(clipped) > 20_000:
                clipped = rng.choice(clipped, 20_000, replace=False)
            kde = gaussian_kde(clipped, bw_method=0.1)
            c   = COLORS[m]
            ax2.plot(xs, kde(xs), color=c, linewidth=1.8)
            ax2.fill_between(xs, kde(xs), alpha=0.15, color=c)
            mean_gap = float(clipped.mean())
            ax2.axvline(mean_gap, color="dimgray", linewidth=1.0, linestyle="--", alpha=0.5)
            ax2.text(mean_gap + 0.2, ax2.get_ylim()[1] * 0.85, f"mean {mean_gap:.1f}s",
                     color="black", fontsize=8, alpha=0.7)
            ax2.set_title("Center ACC — Time Gap Distribution", fontsize=11, pad=8)
            ax2.set_ylabel("Density", color="gray", labelpad=6)
            ax2.set_xlim(0, 15)
            ax2.set_yticks([])
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
            ax2.spines["left"].set_visible(False)
            ax2.spines["bottom"].set_color("lightgray")
            ax2.tick_params(colors="gray", length=3)
        axes2[-1].set_xlabel("Time gap (s)", color="gray", labelpad=6)
        plt.tight_layout()
        _savefig(fig2, "plot_time_gap")

    if FUN:
        FUN_DISPLAY = {
            "default":     "Normal Cars",
            "timegap 1.5": "Smart Cars (1.5s gap)",
            "timegap 2":   "Smart Cars (2s gap)",
            "timegap 2.5": "Smart Cars (2.5s gap)",
            "center 0.25": "Smart Cars (Centering)",
        }
        FUN_LS = {"default": "--"}

        plt.rcParams.update({
            "font.family":        "sans-serif",
            "font.sans-serif":    ["Lucida Sans Unicode", "Lucida Sans", "sans-serif"],
            "font.size":          13,
            "axes.grid":          False,
            "axes.spines.top":    False,
            "axes.spines.right":  False,
            "axes.unicode_minus": False,
        })

        fun_charts = [
            # (data_key, fname, title, y_label, y_lo_name, y_mid_name, y_hi_name, invert_labels, legend_loc)
            ("vel",  "plot_fun_velocity",   "More Smart Cars = Faster Traffic?",
             "Traffic Speed", "Slow",      "Medium",   "Fast",     False, "upper left"),
            ("std",  "plot_fun_smoothness", "More Smart Cars = Smoother Traffic?",
             "Traffic Flow",  "Uniform",   "Mixed",    "Chaotic",  False, "lower left"),
            ("fuel", "plot_fun_fuel",       "More Smart Cars = Less Fuel Wasted?",
             "Fuel Waste",    "Efficient", "Moderate", "Wasteful", False, "upper right"),
        ]

        def _fun_plot(data_key, fname, title, ylabel, lo_label, mid_label, hi_label, invert, legend_loc):
            fig_f, ax_f = plt.subplots(figsize=(9, 6))
            ax_f.set_title(title, fontsize=17, pad=14)
            ax_f.set_xlabel("% of Smart Cars on the Road", fontsize=13, labelpad=8)
            ax_f.set_ylabel(ylabel, fontsize=13, labelpad=8)

            all_vals = np.concatenate([np.array(plot_data[m][data_key]) for m in test_models])
            y_lo, y_hi = all_vals.min(), all_vals.max()
            y_mid = (y_lo + y_hi) / 2

            for model in test_models:
                pens = plot_data[model]["pen"]
                vals = np.array(plot_data[model][data_key])
                if model == "default":
                    ax_f.axhline(vals[0], color=COLORS[model], linestyle="--", linewidth=1.8,
                                 label=FUN_DISPLAY[model])
                else:
                    ax_f.plot(pens, vals, color=COLORS[model], linestyle="-", linewidth=2.8,
                              label=FUN_DISPLAY[model], solid_capstyle="round")

            pad = (y_hi - y_lo) * 0.08
            ax_f.set_ylim(y_lo - pad, y_hi + pad)
            ax_f.set_yticks([y_lo, y_mid, y_hi])
            labels = [lo_label, mid_label, hi_label]
            if invert:
                labels = labels[::-1]
            ax_f.set_yticklabels(labels, fontsize=13)

            ax_f.set_xlim(0, 100)
            ax_f.set_xticks([0, 25, 50, 75, 100])
            ax_f.set_xticklabels(["0%\n(None)", "25%", "50%\n(Half)", "75%", "100%\n(All)"], fontsize=11)

            ax_f.spines["left"].set_color("#cccccc")
            ax_f.spines["bottom"].set_color("#cccccc")
            ax_f.tick_params(colors="#888888", length=4)
            ax_f.yaxis.label.set_color("#555555")
            ax_f.xaxis.label.set_color("#555555")

            ax_f.legend(loc=legend_loc, frameon=False, fontsize=10)
            fig_f.tight_layout()
            _savefig(fig_f, fname)

        for args in fun_charts:
            _fun_plot(*args)

        # ── Fun ridgeline: acceleration distributions ──────────────────────────
        if model_accs:
            from matplotlib import cm as _cm
            _rng_fun = np.random.default_rng(RANDOM_SEED if RANDOM_SEED is not None else 42)

            def _get_arrs_fun(m, pen):
                v = model_accs.get((m, pen))
                if v is None:
                    return []
                arrs = [v] if isinstance(v, np.ndarray) else list(v)
                return [a.ravel() for a in arrs if isinstance(a, np.ndarray) and a.ndim >= 1 and len(a) > 0]

            _FUN_RIDGE_PENS   = [0, 25, 50, 75, 100]
            _FUN_RIDGE_LABELS = ["0%\n(None)", "25%", "50%\n(Half)", "75%", "100%\n(All)"]
            _xs_r = np.linspace(-2.0, 2.0, 500)

            _def_arrs_r = _get_arrs_fun("default", 0)
            _def_kde_r  = None
            if _def_arrs_r:
                _dv = np.concatenate(_def_arrs_r)
                if len(_dv) > 20_000:
                    _dv = _rng_fun.choice(_dv, 20_000, replace=False)
                _def_kde_r = gaussian_kde(_dv, bw_method=0.1)

            _FUN_RIDGE_MODELS = [
                ("timegap 1.5", _cm.Greens,  "Smart Cars (1.5s gap)"),
                ("center 0.25", _cm.Oranges, "Smart Cars (Centering)"),
            ]

            # build KDEs for both models with shared global max
            _all_kdes_pair = {}
            _gmax_r = 1e-9
            for _rm, _, _ in _FUN_RIDGE_MODELS:
                for _pen in _FUN_RIDGE_PENS:
                    _arrs = _get_arrs_fun("default" if _pen == 0 else _rm, 0 if _pen == 0 else _pen)
                    if _arrs:
                        _v = np.concatenate(_arrs)
                        if len(_v) > 20_000:
                            _v = _rng_fun.choice(_v, 20_000, replace=False)
                        _k = gaussian_kde(_v, bw_method=0.1)
                        _all_kdes_pair[(_rm, _pen)] = _k
                        _gmax_r = max(_gmax_r, _k(_xs_r).max())
            if _def_kde_r is not None:
                _gmax_r = max(_gmax_r, _def_kde_r(_xs_r).max())

            if _all_kdes_pair:
                _ROW_STEP_F = 0.65
                _KDE_H_F    = 2.0
                _n_rows     = len(_FUN_RIDGE_PENS)
                _ylim_top   = (_n_rows - 1) * _ROW_STEP_F + _KDE_H_F * 1.02

                fig_r, (_ax_left, _ax_right) = plt.subplots(1, 2, figsize=(9, 6), sharey=True)
                fig_r.subplots_adjust(wspace=0, top=0.84, bottom=0.10)
                fig_r.suptitle("Smart Cars = Comfortable Rides?", fontsize=15, y=0.97)

                def _draw_fun_ridge(ax, model, cmap, title, mirror=False):
                    ax.set_title(title, fontsize=13, color=cmap(0.65), pad=10)
                    ax.axvline(0, color="#cccccc", linewidth=1.0, linestyle="--", zorder=0)
                    ax.set_xlim(-2.0, 2.0)
                    ax.set_ylim(0, _ylim_top)
                    for _sp in ["top", "right", "left"]:
                        ax.spines[_sp].set_visible(False)
                    ax.spines["bottom"].set_color("#cccccc")
                    ax.tick_params(axis="x", colors="#888888", length=4)
                    ax.tick_params(axis="y", length=0)
                    ax.set_xlabel("Acceleration (m/s²)", fontsize=11, labelpad=8, color="#555555")
                    if mirror:
                        ax.invert_xaxis()
                    for _ri, _pen in enumerate(_FUN_RIDGE_PENS):
                        _base = _ri * _ROW_STEP_F
                        _z    = _n_rows - _ri
                        _frac = 0.35 + 0.55 * (_ri / max(_n_rows - 1, 1))
                        _kde  = _all_kdes_pair.get((model, _pen))
                        if _pen == 0 and _def_kde_r is not None:
                            _y = _def_kde_r(_xs_r) / _gmax_r * _KDE_H_F + _base
                            ax.fill_between(_xs_r, _base, _y, color="#cccccc", alpha=0.85, zorder=_z)
                            ax.plot(_xs_r, _y, color="dimgray", linewidth=1.2, zorder=_z + 0.1)
                        elif _kde is not None:
                            _y = _kde(_xs_r) / _gmax_r * _KDE_H_F + _base
                            ax.fill_between(_xs_r, _base, _y, color=cmap(_frac), alpha=0.9, zorder=_z)
                            ax.plot(_xs_r, _y, color="white", linewidth=0.6, zorder=_z + 0.1)
                            if _def_kde_r is not None:
                                _y_def = _def_kde_r(_xs_r) / _gmax_r * _KDE_H_F + _base
                                ax.plot(_xs_r, _y_def, color="dimgray", linewidth=0.9,
                                        linestyle="--", alpha=0.4, zorder=_z + 0.2)

                _draw_fun_ridge(_ax_left,  "timegap 1.5", _cm.Greens,  "Smart Cars\n(1.5s gap)",  mirror=True)
                _draw_fun_ridge(_ax_right, "center 0.25", _cm.Oranges, "Smart Cars\n(Centering)", mirror=False)

                # shared y-axis labels on left panel
                _ax_left.set_yticks([i * _ROW_STEP_F for i in range(_n_rows)])
                _ax_left.set_yticklabels(_FUN_RIDGE_LABELS, fontsize=11, color="#555555")

                # center divider line
                fig_r.canvas.draw()
                _xc = _ax_left.get_position().x1
                fig_r.add_artist(plt.Line2D([_xc, _xc], [0.12, 0.88],
                                 transform=fig_r.transFigure, color="#cccccc", linewidth=1))

                _savefig(fig_r, "plot_fun_accel_compare", tight=False)

        # ── Fun time gap plot ──────────────────────────────────────────────────
        if center_gaps:
            _center_m_fun = [m for m in test_models if m.startswith("center") and m in center_gaps]
            if _center_m_fun:
                _rng_tg = np.random.default_rng(RANDOM_SEED if RANDOM_SEED is not None else 42)
                _xs_tg  = np.linspace(0, 15, 500)
                fig_tg, ax_tg = plt.subplots(figsize=(9, 6))
                ax_tg.set_title("More Smart Cars = Safer Driving?", fontsize=16, pad=14)
                ax_tg.set_xlabel("Time Gap Between Cars (seconds)", fontsize=13, labelpad=8)
                ax_tg.set_ylabel("How Common", fontsize=13, labelpad=8)
                for _m in _center_m_fun:
                    _g = center_gaps[_m] if isinstance(center_gaps[_m], np.ndarray) else np.concatenate(center_gaps[_m])
                    _gc = _g[(_g >= 0) & (_g <= 15)]
                    if len(_gc) > 20_000:
                        _gc = _rng_tg.choice(_gc, 20_000, replace=False)
                    _kde_tg   = gaussian_kde(_gc, bw_method=0.1)
                    _c        = COLORS[_m]
                    _mean_gap = float(_gc.mean())
                    ax_tg.plot(_xs_tg, _kde_tg(_xs_tg), color=_c, linewidth=2.8, solid_capstyle="round")
                    ax_tg.fill_between(_xs_tg, _kde_tg(_xs_tg), alpha=0.2, color=_c)
                    ax_tg.axvline(_mean_gap, color="#555555", linewidth=1.2, linestyle="--", alpha=0.6)
                    ax_tg.text(_mean_gap + 0.3, ax_tg.get_ylim()[1] * 0.75,
                               f"avg: {_mean_gap:.1f}s", color="#555555", fontsize=11)
                ax_tg.set_xlim(0, 15)
                ax_tg.set_yticks([])
                for _sp in ["top", "right", "left"]:
                    ax_tg.spines[_sp].set_visible(False)
                ax_tg.spines["bottom"].set_color("#cccccc")
                ax_tg.tick_params(colors="#888888", length=4)
                ax_tg.xaxis.label.set_color("#555555")
                ax_tg.yaxis.label.set_color("#555555")
                fig_tg.tight_layout()
                _savefig(fig_tg, "plot_fun_time_gap")

    if INTERACTIVE:
        import mplcursors
        for fig, path, baseline in _saved_pngs:
            print(f"Saved {path}")
            if baseline is not None:
                cursor = mplcursors.cursor(fig.axes[0].lines, hover=True)
                def _make_handler(bl):
                    @cursor.connect("add")
                    def _on_add(sel):
                        x, y = sel.target
                        model_name = sel.artist.get_gid() or ""
                        line_color = sel.artist.get_color()
                        pct = (y - bl) / abs(bl) * 100
                        sel.annotation.set_text(
                            f"{model_name}\npen={x:.0f}%\nval={y:.3f}  ({pct:+.1f}%)"
                        )
                        sel.annotation.set_color(line_color)
                        sel.annotation.get_bbox_patch().set(fc="white", ec=line_color, alpha=0.9)
                        sel.annotation.arrow_patch.set_visible(False)
                _make_handler(baseline)
        plt.show()
    else:
        for _, path, _bl in _saved_pngs:
            print(f"\n── {path} ──")
            subprocess.run(["chafa", path])
