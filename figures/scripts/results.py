"""Plots of what is in results/: datasets, precision maps, speed on processor and logic, where time goes, resources.

    python figures/scripts/results.py                 # all plots whose data is there
    python figures/scripts/results.py sections grid   # some of them
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle
from matplotlib.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from style import (ALERT, ARRAY, BASE, BITS, DARK, FAINT, FIXED, GRID, INK, MARK, NOTE, ON_BITS, PACKED, PAPER, PL, PLANES, PS, RESULTS, ROOT, SOFT, TICK, TINT, TITLES, W, letter, load, plt, save_plot, title)

from y8mix import data

LOSS = LinearSegmentedColormap.from_list("loss", ["#ffffff", "#fbe0dc", "#f3a99f", "#e06a5f", "#b8302f", "#7a1218"])
TASKS = ("mnist", "fashion", "cifar10", "imagenette")
have = lambda name: (RESULTS / f"{name}.json").exists()
short = lambda text: text.split()[0] if len(set(text.split())) == 1 else "mixed"


def pmap(task):
    """Name of the precision map of a task; for photographs the one of the network that begins with the published backbone."""
    return next((n for n in (f"precision_map_{task}_published", f"precision_map_{task}") if have(n)), None)


def ink_on(rgb):
    r, g, b = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb[:3])
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.3 else PAPER


def samples():
    rows = [t for t in ("mnist", "fashion", "cifar10")]
    fig, axes = plt.subplots(3, 10, figsize=(W, 3.95))
    fig.subplots_adjust(left=0.012, right=0.988, top=0.9, bottom=0.055, wspace=0.09, hspace=0.62)
    for r, t in enumerate(rows):
        d = data.load(t, "test")
        for k in range(10):
            ax = axes[r, k]
            i = np.flatnonzero(d.y_test == k)[3 if t == "cifar10" else 1]
            x = d.x_test[i]
            ax.imshow(np.repeat(x, 3, 2) if x.shape[2] == 1 else x, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_xlabel(d.names[k] if hasattr(d, "names") else data.CLASSES[t][k], fontsize=TICK, color=SOFT, labelpad=3)
        axes[r, 0].set_title(TITLES[t] + {"mnist": ": simple", "fashion": ": simple, but less so", "cifar10": ": average"}[t], fontsize=NOTE, loc="left", pad=5, fontweight="bold")
    return save_plot(fig, "samples")


def heat(ax, v, limit, fmt="{:.1f}", size=TICK):
    """Cells with their loss in points; zero stays white."""
    v = np.asarray(v, float)
    c = LOSS(np.clip(np.sqrt(np.clip(v, 0, None) / limit), 0, 1))
    ax.imshow(c, aspect="auto", interpolation="nearest")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            s = max(v[i, j], 0)
            ax.text(j, i, "0" if s < 0.05 else fmt.format(s) if s < 9.95 else f"{s:.0f}", ha="center", va="center", fontsize=size, color=ink_on(c[i, j]))
    ax.set_xticks(np.arange(-0.5, v.shape[1]), minor=True), ax.set_yticks(np.arange(-0.5, v.shape[0]), minor=True)
    ax.grid(False), ax.grid(which="minor", color="#e2e2e2", lw=0.8)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def sections():
    """One section at a time, everything else in floating point."""
    tasks = [t for t in TASKS if pmap(t)]
    maps = [load(pmap(t)) for t in tasks]
    n = [len(m["sections"]) for m in maps]
    row, gap, top, bottom = 0.27, 0.62, 0.75, 0.42
    H = top + sum(n) * row + gap * (len(n) - 1) + bottom
    fig = plt.figure(figsize=(W, H))
    y = H - top
    for m, t, k in zip(maps, tasks, n):
        for j, what in enumerate(("weights", "activations")):
            ax = fig.add_axes([(2.05 + 4.05 * j) / W, (y - k * row) / H, 3.75 / W, k * row / H])
            v = [[100 * (m["float"] - s[what][str(b)]) for b in range(2, 9)] for s in m["sections"]]
            heat(ax, v, 40)
            ax.set_yticks(range(k), m["names"] if j == 0 else [""] * k)
            ax.set_xticks(range(7), range(2, 9))
            ax.xaxis.tick_bottom()
            ax.set_xlabel("")
            if m is not maps[-1]:
                ax.set_xticklabels([])
            if j == 0:
                fig.text(0.1 / W, (y + 0.17) / H, f"{TITLES[t]}: {100 * m['float']:.1f} % without rounding", fontsize=NOTE, fontweight="bold", va="center")
        y -= k * row + gap
    for j, what in enumerate(("bits of the weights", "bits of the maps")):
        fig.text((2.05 + 4.05 * j + 1.875) / W, 0.1 / H, what, fontsize=NOTE, ha="center", va="center")
        fig.text((2.05 + 4.05 * j + 1.875) / W, (H - 0.18) / H, ("Rounded weights", "Rounded maps")[j] + " in one section: points lost", fontsize=NOTE, ha="center", va="center")
    return save_plot(fig, "sections")


def grid():
    """Weights and maps of all sections, every pair of bits, nothing trained."""
    tasks = [t for t in TASKS if pmap(t)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(W, 0.95 + W / max(len(tasks), 3) * 0.86), squeeze=False)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.8, bottom=0.17, wspace=0.09)
    for ax, t in zip(axes[0], tasks):
        m = load(pmap(t))
        heat(ax, 100 * (m["float"] - np.array(m["grid"])), 40)
        ax.set_xticks(range(7), range(2, 9))
        ax.set_yticks(range(7), range(2, 9) if ax is axes[0, 0] else [""] * 7)
        ax.set_xlabel("bits of the maps")
        ax.set_title(TITLES[t], fontsize=NOTE, fontweight="bold", loc="left", pad=6)
        for w, a in ((8, 8), (4, 8), (4, 4), (2, 8), (2, 4)):
            ax.add_patch(Rectangle((a - 2.5, w - 2.5), 1, 1, fc="none", ec=INK, lw=1.6, zorder=5, clip_on=False))
    axes[0, 0].set_ylabel("bits of the weights")
    fig.text(0.065, 0.94, "Points lost when all sections are rounded and nothing is trained. Frames: the precisions of the integer networks", fontsize=NOTE, va="center")
    return save_plot(fig, "grid")


def times():
    """(task, precision) -> milliseconds in the logic per array."""
    t = load("transfers")
    return {(r["task"], r["array"], r["precision"]): r["clocks"] / t["mhz"] / 1e3 for r in t["networks"]}


def place(ax, labels, marks):
    """Labels next to their points, where no marker, no line and no other label lies."""
    fig = ax.figure
    fig.canvas.draw()
    r, k = fig.canvas.get_renderer(), fig.dpi / 72
    px = ax.transData.transform
    taken = [(*(px((x, y)) - m * k), *(px((x, y)) + m * k)) for x, y, m in marks]
    for l in ax.lines:
        if l.get_linestyle() == "-":
            q = px(np.column_stack(l.get_data()))
            for u, v in zip(q, q[1:]):
                for f in np.linspace(0, 1, max(2, int(np.hypot(*(v - u)) / 3))):
                    c = u + f * (v - u)
                    taken.append((*(c - 1.5 * k), *(c + 1.5 * k)))
    taken = np.array(taken)
    box = ax.get_window_extent(r)
    spots = [(9, 0, "left", "center"), (9, -5, "left", "center"), (0, -15, "center", "center"), (0, 14, "center", "center"), (9, 6, "left", "center"), (12, 0, "left", "center"), (-9, 0, "right", "center"), (-9, 7, "right", "center"),
             (-9, -7, "right", "center"), (12, -12, "left", "center"), (12, 12, "left", "center"), (0, -20, "center", "center"), (-12, 14, "right", "center")]
    for x, y, text, look in labels:
        best = None
        for dx, dy, ha, va in spots:
            t = ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va, fontsize=TICK, zorder=8, **look)
            t.update_positions(r)                                      # an annotation knows its place only after this
            e = Text.get_window_extent(t, r)
            hit = int(((taken[:, 0] < e.x1 + 1) & (taken[:, 2] > e.x0 - 1) & (taken[:, 1] < e.y1) & (taken[:, 3] > e.y0)).sum()) + 50 * (e.x0 < box.x0 or e.x1 > box.x1 + 12 * k or e.y0 < box.y0)
            t.remove()
            if best is None or hit < best[0]:
                best = hit, dx, dy, ha, va, (e.x0, e.y0, e.x1, e.y1)
            if not hit:
                break
        ax.annotate(text, (x, y), textcoords="offset points", xytext=best[1:3], ha=best[3], va=best[4], fontsize=TICK, zorder=8, **look)
        taken = np.vstack([taken, best[5]])


def accuracies():
    """(task, precision) -> percent. Networks for photographs exist twice; those that begin with the published backbone come first, as in scripts/tables.py."""
    out = {}
    for r in sorted(load("accuracy"), key=lambda r: "published" in r["name"]):
        out[r["task"], r["precision"]] = 100 * r["accuracy"]
    if any("published" in r["name"] for r in load("accuracy")):
        keep = {r["precision"] for r in load("accuracy") if r["task"] == "imagenette" and "published" in r["name"]}
        out = {k: v for k, v in out.items() if k[0] != "imagenette" or k[1] in keep}
    return out


def pareto():
    """Every network on every array. The labels stand to the right of the markers, below the lines that connect the best networks of an array."""
    acc, ms = accuracies(), times()
    tasks = [t for t in TASKS if any(k[0] == t for k in acc)]
    rows = (len(tasks) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(W, 0.75 + 3.15 * rows), squeeze=False)
    fig.subplots_adjust(left=0.065, right=0.985, top=1 - 0.75 / (0.75 + 3.15 * rows), bottom=0.5 / (0.75 + 3.15 * rows), wspace=0.14, hspace=0.36)
    look = dict(fixed=dict(marker="s", ms=13, mfc="none", mew=1.6), packed=dict(marker="D", ms=8, mfc=PACKED, mew=0), planes=dict(marker="o", ms=8.5, mfc=PLANES, mew=0))
    for ax, t in zip(axes.flat, tasks):
        every = []
        for array in ("fixed", "packed", "planes"):
            pts = sorted((ms[k], acc[t, k[2]], k[2]) for k in ms if k[0] == t and k[1] == array and (t, k[2]) in acc)
            if not pts:
                continue
            every += [(*q, array) for q in pts]
            ax.plot([q[0] for q in pts], [q[1] for q in pts], ls="none", mec=ARRAY[array], zorder=3 + ("fixed", "packed", "planes").index(array), label=array, clip_on=False, **look[array])
            best, front = -1, []
            for q in pts:
                if q[1] > best:
                    front.append(q)
                    best = q[1]
            if array != "fixed":
                ax.plot([q[0] for q in front], [q[1] for q in front], color=ARRAY[array], lw=1.4, alpha=0.55, zorder=2)
        x0, x1 = min(q[0] for q in every), max(q[0] for q in every)
        y0, y1 = min(q[1] for q in every), max(q[1] for q in every)
        ax.set_xlim(x0 - 0.07 * (x1 - x0), x1 + 0.13 * (x1 - x0))
        ax.set_ylim(y0 - 0.1 * (y1 - y0), y1 + 0.1 * (y1 - y0))
        ax.set_title(TITLES[t], fontsize=NOTE, fontweight="bold", loc="left", pad=6)
        labels = []
        for x, y, text, array in sorted(every, key=lambda q: (q[3] != "planes", -q[1])):
            twin = {"fixed": "packed", "packed": "planes"}.get(array)              # one label where two arrays need the same time
            if not any(q[2] == text and q[3] == twin and abs(q[0] - x) < 0.02 * x for q in every):
                labels.append((x, y, short(text).replace("/", " / "), dict(color=DARK[array], fontweight="bold" if short(text) == "mixed" else "normal")))
        place(ax, labels, [(q[0], q[1], 8 if q[3] == "fixed" else 5.5) for q in every])
    for ax in axes[-1]:
        ax.set_xlabel("milliseconds per picture in the logic at 100 MHz")
    for ax in axes[:, 0]:
        ax.set_ylabel("right answers, test pictures, %")
    for ax in axes.flat[len(tasks):]:
        ax.set_visible(False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncols=3, bbox_to_anchor=(0.99, 1.0), handletextpad=0.4, columnspacing=1.6)
    fig.text(0.065, 1 - 0.2 / (0.75 + 3.15 * rows), "Bits of weights / maps; mixed: an assignment of its own for every section", fontsize=NOTE, va="center")
    return save_plot(fig, "pareto")


def ps_ladder():
    p = load("ps_profile")
    e, two = p["engine"], p["two_core_speedup"]
    rows = [("Python, loops", p["python"]["loops cifar10"]["ms"]), ("Python, NumPy", p["python"]["numpy cifar10"]["ms"]), ("C++, textbook", e["cifar10 8/8 plain"]["ms"]), ("C++, the compiler vectorises", e["cifar10 8/8 compiler"]["ms"]),
            ("NEON, 8 / 8 bits", e["cifar10 8/8 neon"]["ms"]), ("NEON, 4 / 8 bits", e["cifar10 4/8 neon"]["ms"]), ("NEON, 4 / 4 bits", e["cifar10 4/4 neon"]["ms"]),
            ("two cores, 8 / 8 bits", [v / two for v in e["cifar10 8/8 neon"]["ms"]]), ("two cores, 4 / 4 bits", [v / two for v in e["cifar10 4/4 neon"]["ms"]])]
    fig, ax = plt.subplots(figsize=(W, 3.9))
    fig.subplots_adjust(left=0.235, right=0.965, top=0.9, bottom=0.14)
    for i, (n, (a, b)) in enumerate(rows):
        ax.plot([a, b], [i, i], color=PS, lw=7, solid_capstyle="round", zorder=4)
        t = f"{a / 1e3:.0f} to {b / 1e3:.0f} s" if a > 5000 else f"{a:,.0f} to {b:,.0f} ms" if a > 100 else f"{a:.1f} to {b:.1f} ms"
        ax.annotate(t, (b, i), textcoords="offset points", xytext=(11, 0), va="center", fontsize=NOTE) if a < 5000 else ax.annotate(t, (a, i), textcoords="offset points", xytext=(-11, 0), va="center", ha="right", fontsize=NOTE)
    ax.set_xscale("log")
    ax.set_xlim(8, 2e5)
    ax.set_xticks([10, 100, 1e3, 1e4, 1e5], ["10 ms", "100 ms", "1 s", "10 s", "100 s"])
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=NOTE)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False), ax.grid(axis="x", visible=True)
    ax.axhline(6.5, color=FAINT, lw=0.8), ax.axhline(3.5, color=FAINT, lw=0.8)
    title(ax, "One CIFAR-10 picture on the Cortex-A9 at 650 MHz (model, fast to slow memory)")
    return save_plot(fig, "ps_ladder")


def pl_ladder():
    r = load("ladder")
    names = ["one multiplier, step by step", "one multiplier, pipeline", "8 inputs", "8 inputs × 8 outputs", "8 × 8 × 4 pixels", "fixed: two products per slice", "packed: four products, 4 / 4 bits", "planes: no multipliers, 4 / 4 bits", "planes: 2 / 4 bits"]
    col = [INK] * 5 + [FIXED, PACKED, PLANES, PLANES]
    fig = plt.figure(figsize=(W, 4.5))
    y = np.arange(len(r))
    boxes = [(0.265, 0.27), (0.6, 0.17), (0.815, 0.17)]
    ax = [fig.add_axes([x, 0.13, w, 0.72]) for x, w in boxes]
    # speed
    v = [x["products"] / x["clocks"] for x in r]
    ax[0].hlines(y, 0.13, v, color="#d5d5d5", lw=1.6, zorder=2)
    for i, x in enumerate(r):
        ax[0].plot(v[i], i, "o", color=col[i], markersize=8, zorder=4)
        ax[0].annotate(f"{v[i]:,.2g}" if v[i] < 10 else f"{v[i]:,.0f}", (v[i], i), textcoords="offset points", xytext=(9, 0), va="center", fontsize=TICK)
    ax[0].set_xscale("log"), ax[0].set_xlim(0.13, 3000)
    ax[0].set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax[0].set_yticks(y, names, fontsize=NOTE)
    title(ax[0], "products per clock")
    # slices and tables
    ax[1].barh(y, [x["dsp"] for x in r], color=col, height=0.6, zorder=3)
    ax[1].axvline(220, color=ALERT, lw=1.4, zorder=4)
    ax[1].text(214, -0.75, "the chip has 220", fontsize=TICK, color="#a82324", ha="right", va="center")
    title(ax[1], "DSP slices")
    ax[2].barh(y, [x["lut_cells"] / 1e3 for x in r], color=col, height=0.6, zorder=3)
    title(ax[2], "LUTs, thousands")
    for i, x in enumerate(r):
        ax[1].text(x["dsp"] + 5, i, f"{x['dsp']}", va="center", fontsize=TICK) if x["dsp"] != 256 else ax[1].text(110, i, "256", va="center", ha="center", fontsize=TICK, color=PAPER, zorder=5)
        ax[2].text(x["lut_cells"] / 1e3 + 0.7, i, f"{x['lut_cells'] / 1e3:.1f}", va="center", fontsize=TICK)
    ax[1].set_xlim(0, 275), ax[1].set_xticks([0, 100, 200])
    ax[2].set_xlim(0, 28), ax[2].set_xticks([0, 10, 20])
    for a in ax:
        a.set_ylim(len(r) - 0.5, -1.1)
        a.grid(axis="y", visible=False), a.grid(axis="x", visible=True)
        a.axhline(4.5, color=FAINT, lw=0.8)
    for a in ax[1:]:
        a.set_yticks([])
    return save_plot(fig, "pl_ladder")


def cuts():
    t = load("transfers")
    tasks = [("cifar10", "8/8"), ("cifar10", "4/4"), ("imagenette", "8/8"), ("imagenette", "4/4")]
    fig, axes = plt.subplots(2, 2, figsize=(W, 6.0))
    fig.subplots_adjust(left=0.065, right=0.99, top=0.885, bottom=0.085, wspace=0.13, hspace=0.42)
    for ax, (task, bits) in zip(axes.flat, tasks):
        rows = [r for r in t["cuts"] if r["task"] == task and r["precision"] == bits]
        k = np.arange(len(rows))
        logic, lo, hi = np.array([r["logic_ms"] for r in rows]), np.array([r["processor_ms"][0] for r in rows]), np.array([r["processor_ms"][1] for r in rows])
        ax.bar(k, lo, color=PS, width=0.62, zorder=3)
        ax.bar(k, hi - lo, bottom=lo, color="#cfc4f9", width=0.62, zorder=3)
        ax.bar(k, logic, bottom=hi, color=PACKED, width=0.62, zorder=3)
        for i, r in enumerate(rows):
            total = f"{logic[i] + lo[i]:.1f}" + ("" if hi[i] - lo[i] < 0.05 else f"–{logic[i] + hi[i]:.1f}")
            ax.text(i, logic[i] + hi[i] + hi.max() * 0.02, total, ha="center", va="bottom", fontsize=TICK)
            kb = 8 * (r["words_in"] + r["words_out"]) / 1e3
            ax.annotate(f"{kb:,.0f} KB" if kb else "0", (i, 0), textcoords="offset points", xytext=(0, -28), ha="center", va="center", fontsize=TICK, color=SOFT, annotation_clip=False)
        ax.set_xticks(k, ["none"] + [str(i) for i in k[1:-1]] + ["all"])
        ax.set_ylim(0, hi.max() * 1.13)
        ax.set_title(f"{TITLES[task]}, {bits.replace('/', ' / ')} bits", fontsize=NOTE, fontweight="bold", loc="left", pad=6)
        ax.tick_params(axis="x", length=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("ms per picture")
    y = 0.965
    for x, c, n in ((0.065, PS, "processor, two cores"), (0.262, "#cfc4f9", "more with slow memory"), (0.475, PACKED, "logic, packed array")):
        fig.add_artist(Rectangle((x, y - 0.011), 0.014, 0.022, fc=c, ec="none", transform=fig.transFigure))
        fig.text(x + 0.02, y, n, fontsize=NOTE, va="center")
    fig.text(0.99, y, "below: sections in the logic, data moved per picture", fontsize=NOTE, va="center", ha="right", color=SOFT)
    return save_plot(fig, "cuts")


def timeline():
    """Where the clocks of a picture go: words that arrive, and layers at work."""
    sys.path.insert(0, str(ROOT / "sim"))
    import vectors
    from y8mix.clocks import timeline as model
    from y8mix.program import Program

    shades = ["#33465a", "#8296ab"]
    fig, axes = plt.subplots(2, 1, figsize=(W, 4.0), sharex=True)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.85, bottom=0.125, hspace=0.62)
    for ax, bits in zip(axes, ("8/8", "4/4")):
        p = Program(vectors.network("cifar10", bits), "packed")
        rows = model(p)
        last = {}
        for r in rows:
            a, w = r["start"] / 1e5, (r["end"] - r["start"]) / 1e5
            if r["kind"] == "layer":
                ax.barh(0, w, left=a, height=0.62, color=shades[r["section"] % 2], ec=PAPER, lw=0.6, zorder=3)
                f, _ = last.get(r["section"], (a, 0))
                last[r["section"]] = f, a + w
            elif r["kind"] in ("weights", "constants", "SiLU table"):
                ax.barh(1, w, left=a, height=0.62, color=BITS[8] if r["kind"] == "weights" else BITS[2], zorder=3)
            elif r["kind"] in ("data", "read"):
                ax.barh(1, w, left=a, height=0.62, color="#8d8d8d", zorder=3)
        for s, (a, b) in last.items():
            ax.text((a + b) / 2, -0.62, p.net.net.section_names()[s].split(",")[0] if b - a > 0.12 else "", ha="center", va="center", fontsize=TICK, color=SOFT)
        ax.set_yticks([0, 1], ["layers", "words in, out"])
        ax.set_ylim(1.45, -0.95)
        ax.grid(axis="y", visible=False), ax.grid(axis="x", visible=True)
        end = rows[-1]["end"] / 1e5
        ax.set_title(f"CIFAR-10, {bits.replace('/', ' / ')} bits: {end:.2f} ms" + ("; the weights do not fit and travel with every picture" if not p.resident else "; the weights stay in the chip"), fontsize=NOTE, pad=5)
    axes[1].set_xlabel("ms at 100 MHz")
    x = 0.115
    for col, n in (("#8d8d8d", "picture, last map"), (BITS[8], "weights"), (BITS[2], "constants, SiLU tables"), (shades[0], "layers, shaded by section")):
        fig.add_artist(Rectangle((x, 0.955), 0.013, 0.028, fc=col, ec="none", transform=fig.transFigure))
        fig.text(x + 0.018, 0.968, n, fontsize=TICK, va="center", color=SOFT)
        x += 0.045 + 0.0093 * len(n)
    return save_plot(fig, "timeline")


def resources():
    b = load("overlay_build")
    s = [n for n in ("fixed", "packed", "planes") if n in b]
    items = [("look-up tables", "lut", 53200), ("flip-flops", "ff", 106400), ("DSP slices", "dsp", 220), ("block memories", "bram36", 140)]
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.35))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.8, bottom=0.12, wspace=0.12)
    for ax, (n, k, of) in zip(axes, items):
        v = [b[d][k] for d in s]
        ax.barh(range(len(s)), [100] * len(s), color="#f1f1f1", height=0.62, zorder=2)
        ax.barh(range(len(s)), [100 * x / of for x in v], color=[ARRAY[d] for d in s], height=0.62, zorder=3)
        for i, x in enumerate(v):
            share = 100 * x / of
            t = f"{x:,g}" if k != "bram36" else f"{x:g}"
            ax.text(share + 2 if share < 60 else share - 2, i, f"{t}  ({share:.0f} %)", va="center", ha="left" if share < 60 else "right", fontsize=TICK, color=PAPER if share >= 60 and s[i] != "packed" else INK, zorder=5)
        ax.set_title(f"{n}, of {of:,}", fontsize=NOTE, pad=6)
        ax.set_yticks(range(len(s)), s if ax is axes[0] else [""] * len(s), fontsize=NOTE)
        ax.set_xticks([])
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        ax.grid(False)
        ax.tick_params(length=0)
        for q in ax.spines.values():
            q.set_visible(False)
    return save_plot(fig, "resources")


def trials():
    """Every run of place and route: how the router comes to an end, and which clock rates result."""
    r = load("overlay_trials")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.7), gridspec_kw=dict(width_ratios=[1.12, 1]))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.15, wspace=0.2)
    # a: wires that two nets claim, pass by pass; zero stands at the lower end of the logarithmic axis
    best = lambda v, d: max((t for t in r if t["version"] == v and t["design"] == d and t["mhz"]), key=lambda t: t["mhz"])
    stuck = next(t for t in r if t["version"] == "crowded")
    floor = 0.45
    runs = [(stuck, ALERT, 1.9, "21,751 look-up tables: stuck"), (best("before", "planes"), "#7cc9b8", 1.9, "19,991, more room around the trees"), (best("after", "planes"), PLANES, 2.4, "the same, copies of registers")]
    for t, c, lw, label in runs:
        n = np.arange(1, len(t["passes"]) + 1)
        v = np.maximum(t["passes"], floor)
        a.plot(n, v, "-", color=c, lw=lw, marker="o", markersize=3.6, zorder=4, label=label)
        if t["passes"][-1] == 0:
            a.plot(n[-1], floor, "o", color=PAPER, markeredgecolor=c, markeredgewidth=1.8, markersize=8, zorder=6, clip_on=False)
    a.set_yscale("log"), a.set_ylim(floor, 1.6e5)
    a.set_yticks([floor, 1, 10, 100, 1000, 10000, 100000], ["0", "1", "10", "100", "1,000", "10,000", "100,000"])
    a.minorticks_off()
    a.set_xlim(0, max(len(t["passes"]) for t, *_ in runs) + 1.5)
    a.set_xlabel("pass of the router")
    title(a, "wires that two nets of `planes` claim".replace("`", ""))
    a.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=1.6, labelspacing=0.45)
    # b: one dot per run; the refinement of `planes` was warm from the beginning
    designs = {"fixed": ("before", "copies", "after"), "packed": ("before", "copies", "after"), "planes": ("before", "after")}
    names = {"before": "before", "copies": "copies", "after": "warm"}
    at, ticks, x0 = {}, [], 0.0
    for d, versions in designs.items():
        for k, v in enumerate(versions):
            y = sorted(t["mhz"] for t in r if t["version"] == v and t["design"] == d and t["mhz"])
            off, last = {}, v == "after"
            for q in y:                                                      # runs of nearly the same clock rate stand side by side
                n = sum(abs(q - w) < 2.6 for w in off)
                off[q] = (n + 1) // 2 * 0.2 * (-1) ** n
                b.plot(x0 + off[q], q, MARK[d], color=PAPER if v == "before" else ARRAY[d], markeredgecolor=ARRAY[d] if v == "before" else PAPER, markeredgewidth=1.4 if v == "before" else 0.9,
                       markersize=7 if d != "packed" else 6, zorder=4, alpha=0.45 if v == "copies" else 1)
            if y and last:
                b.plot(x0 + off[y[-1]], y[-1], "o", color="none", markeredgecolor=INK, markeredgewidth=1.2, markersize=13, zorder=5)
                b.annotate(f"{y[-1]:.0f}", (x0 + off[y[-1]], y[-1]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=TICK)
            ticks.append((x0, names[v] if d != "planes" or v == "before" else "copies"))
            at.setdefault(d, []).append(x0)
            x0 += 1
        x0 += 0.45
    b.axhline(100, color=FAINT, lw=1.2, zorder=2)
    b.text(2.0, 99.0, "clock of\nthe overlays", fontsize=TICK, color=SOFT, ha="center", va="top")
    b.set_xticks([x for x, _ in ticks], [n for _, n in ticks])
    for d, x in at.items():
        b.text(sum(x) / len(x), -0.155, d, transform=b.get_xaxis_transform(), ha="center", va="top", fontsize=NOTE, fontweight="bold", color=DARK[d])
    b.set_xlim(-0.6, x0 - 0.9), b.set_ylim(75, 167)
    b.set_ylabel("possible clock rate, MHz")
    title(b, "every run of place and route, one dot each")
    letter(a, "a", dx=-0.09), letter(b, "b", dx=-0.09)
    return save_plot(fig, "trials")


def rounding():
    """The same channels of the same picture in networks with eight, four and two bits."""
    from y8mix.integers import Network, run

    names = [("fashion_w8a8", "8 / 8 bits"), ("fashion_w4a4", "4 / 4 bits"), ("fashion_w2a4", "2 / 4 bits")]
    nets = [Network.load(n) for n, _ in names]
    x = data.load("fashion", "test").x_test[[0]]
    layers = [("0", 16), ("1", 8), ("2", 8), ("3", 4)]
    traces = []
    for n in nets:
        t = {}
        run(n, x, t)
        traces.append(t)
    picks = [("0", 4), ("1", 4), ("2.cv2", 4)]
    fig = plt.figure(figsize=(W, 4.35))
    cell, y0 = 0.72, 2.92
    ax = fig.add_axes([0.1 / W, (y0 - 1.75) / 4.35, 1.5 / W, 1.5 / 4.35])
    ax.imshow(x[0, ..., 0], cmap="gray", interpolation="nearest"), ax.axis("off")
    fig.text(0.85 / W, (y0 - 0.1) / 4.35, "picture", fontsize=NOTE, ha="center", va="center")
    for r, ((_, label), n, t) in enumerate(zip(names, nets, traces)):
        y = y0 - 1.18 * r
        fig.text(2.72 / W, (y + cell / 2) / 4.35, label, fontsize=NOTE, ha="right", va="center", fontweight="bold", color=DARK["bits"])
        for c, (l, k) in enumerate(picks):
            ref = traces[0][l][0].astype(float)
            order = np.argsort(-ref.std((0, 1)))[:3]
            for q, ch in enumerate(order):
                o = next(o for o in n.ops if o.name == l)
                step, z, bits = n.maps[o.dst.scale]
                m = (t[l][0][..., ch].astype(float) - z) * step
                full = (ref[..., ch] - nets[0].maps[o.dst.scale][1]) * nets[0].maps[o.dst.scale][0]
                a = fig.add_axes([(2.92 + 2.4 * c + 0.76 * q) / W, y / 4.35, cell / W, cell / 4.35])
                a.imshow(m, cmap="magma", vmin=min(0, full.min()), vmax=full.max(), interpolation="nearest"), a.axis("off")
        if r == 0:
            for c, (l, k) in enumerate(picks):
                fig.text((2.92 + 2.4 * c + 1.12) / W, (y0 + cell + 0.2) / 4.35, ["first convolution", "second convolution", "end of the first C2f"][c], fontsize=NOTE, ha="center", va="center")
    fig.text(0.1 / W, 4.18 / 4.35, "Three channels of three layers: what fewer bits leave of a map (same scale in every column)", fontsize=NOTE, va="center")
    return save_plot(fig, "rounding")


PLOTS_ = dict(samples=samples, sections=sections, grid=grid, pareto=pareto, ps_ladder=ps_ladder, pl_ladder=pl_ladder, cuts=cuts, timeline=timeline, resources=resources, trials=trials, rounding=rounding)

if __name__ == "__main__":
    ok = True
    for n in sys.argv[1:] or PLOTS_:
        try:
            ok &= PLOTS_[n]() is not False
        except FileNotFoundError as e:
            print(f"{n}: {e}")
    sys.exit(not ok)
