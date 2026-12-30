# ============================================================
# plot_results.py : 보고서용 그래프와 비교표 생성
#   실행: python3 plot_results.py
#   출력: figures/*.png, tables/*.csv
#   - 실험 csv와 logs/ 를 읽기만 하고, 실험 결과 파일은 수정하지 않음
#   - Multi-start 결과가 아직 없으면 그 부분은 자동으로 건너뜀 (다시 실행하면 추가됨)
# ============================================================
import bisect
import csv
import glob
import os
import statistics
import warnings

import matplotlib
matplotlib.use("Agg")                 # 창 없이 파일로만 저장
warnings.filterwarnings("ignore", message="All-NaN slice")
import matplotlib.pyplot as plt
import numpy as np

# ---------- 색/스타일 (구분하기 쉬운 고정 순서 팔레트) ----------
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})

INSTANCES = [50, 100, 200, 318, 600]
LIMIT = {50: 10, 100: 30, 200: 100, 318: 200, 600: 600}
OPTIMAL = {50: 313.9512, 100: 1111.04}   # 좌표 구조로 최적이 확인되는 인스턴스만
METHOD_COLOR = {"2opt": SERIES[0], "ms": SERIES[1], "hy": SERIES[2], "pg": SERIES[3]}   # 방법별 색 고정 (그림 4, 5 공통)
os.makedirs("figures", exist_ok=True)
os.makedirs("tables", exist_ok=True)


# ---------- 읽기 도우미 ----------
def read_csv(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def load_log(path):
    # 세대별 로그 → (gen, time, best, avg) 리스트 4개
    g, t, b, a = [], [], [], []
    for r in read_csv(path):
        g.append(int(r["gen"])); t.append(float(r["time_s"]))
        b.append(float(r["best"])); a.append(float(r["avg"]))
    return g, t, b, a


def step_at(xs, ys, x):
    # 계단식 값: x 이전(포함) 마지막 기록값, 기록 전이면 nan
    i = bisect.bisect_right(xs, x) - 1
    return ys[i] if i >= 0 else np.nan


def median_curve(curves, grid):
    # 여러 run의 계단 곡선을 grid 위에서 중앙값으로 합침
    vals = np.array([[step_at(xs, ys, x) for x in grid] for xs, ys in curves])
    with np.errstate(all="ignore"):
        return np.nanmedian(vals, axis=0), np.nanmin(vals, axis=0), np.nanmax(vals, axis=0)


main = read_csv("hybrid_main.csv")
nn0 = {int(r["n"]): float(r["nn0_len"]) for r in read_csv("nn_start0.csv")}
single = {int(r["n"]): r for r in read_csv("2opt_single_summary.csv")}
ms_runs = read_csv("multistart_runs.csv")
pure_ga = read_csv("hybrid_pure_ga.csv")          # [실험 4] 순수 GA (없으면 빈 리스트)


# ============================================================
# [그림 1] 대표 run 수렴 (과제 6.2) : 인스턴스마다 1장
#   (a) 대표 run의 세대별 population best / average
#   (b) 20 seeds 전체의 time vs best (대표 run 강조)
#   대표 run = 20 seeds 중 최종 best가 중앙값에 가장 가까운 seed
# ============================================================
def fig_convergence(n):
    rows = [r for r in main if int(r["n"]) == n]
    if not rows:
        return None
    med = statistics.median(float(r["best_len"]) for r in rows)
    rep = min(rows, key=lambda r: (abs(float(r["best_len"]) - med), int(r["seed"])))
    seed = int(rep["seed"])
    g, t, b, a = load_log(f"logs/hybrid_n{n}_ls1.0_seed{seed}.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(g, a, color=SERIES[1], label="population average")
    ax1.plot(g, b, color=SERIES[0], label="population best")
    ax1.set_xlabel("generation"); ax1.set_ylabel("tour length")
    ax1.set_title(f"(a) Representative run (seed {seed}): best & average per generation")
    ax1.legend()

    for r in rows:
        _, tt, bb, _ = load_log(f"logs/hybrid_n{n}_ls1.0_seed{r['seed']}.csv")
        if int(r["seed"]) != seed:
            ax2.step(tt, bb, where="post", color=MUTED, linewidth=0.8, alpha=0.6)
    ax2.step(t, b, where="post", color=SERIES[0], label=f"seed {seed} (representative)")
    ax2.plot([], [], color=MUTED, linewidth=0.8, label="other seeds")
    if n in OPTIMAL:
        ax2.axhline(OPTIMAL[n], color=INK2, linestyle="--", linewidth=1, label=f"optimal = {OPTIMAL[n]:.2f}")
    ax2.set_xlim(0, LIMIT[n])
    ax2.set_xlabel("time (s)"); ax2.set_ylabel("best tour length")
    ax2.set_title(f"(b) Best over time, {len(rows)} seeds")
    ax2.legend()

    fig.suptitle(f"Hybrid GA convergence, n={n} (time limit {LIMIT[n]} s)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    out = f"figures/fig1_convergence_n{n}.png"
    fig.savefig(out); plt.close(fig)
    return out, seed


# ============================================================
# [그림 2] 2-OPT 적용 정책 비교 (n=318, seed 0~4)
#   (a) 정책별 최종 best 분포 (점 = seed, 세로 막대 = 평균) + 2-OPT 1회 기준선
#   (b) 정책별 time vs best 중앙값 곡선
# ============================================================
POLICIES = [   # (tag, 표시 이름) : 진행정리 문서의 ①~⑥ 번호와 동일
    ("ls1.0",      "(1) init + all children  [adopted]"),
    ("ls0.1",      "(2) init + random 10% of children"),
    ("child_only", "(4) children only (random init)"),
    ("elite2",     "(6) init + elite 2 children"),
    ("init_only",  "(3) init only"),
    ("pure_ga",    "(5) pure GA (no 2-OPT)"),
]

def fig_policy():
    rows = [r for r in read_csv("hybrid_lsrate_n318.csv") if int(r["seed"]) < 5 and r["tag"] in ("ls1.0", "ls0.1")]
    rows += read_csv("hybrid_policy_n318.csv")
    if not rows:
        return None
    by = {}
    for r in rows:
        by.setdefault(r["tag"], []).append(r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.05, 1]})
    ys = list(range(len(POLICIES)))[::-1]
    for y, (tag, label) in zip(ys, POLICIES):
        vals = [float(r["best_len"]) for r in by.get(tag, [])]
        if not vals:
            continue
        color = SERIES[0] if tag == "ls1.0" else INK2
        jitter = np.linspace(-0.12, 0.12, len(vals))
        ax1.scatter(vals, [y + j for j in jitter], s=36, color=color, edgecolor=SURFACE, linewidth=1, zorder=3)
        m = statistics.mean(vals)
        ax1.plot([m, m], [y - 0.28, y + 0.28], color=INK, linewidth=2, zorder=4)
        ax1.text(max(vals) + 1.2, y, f"mean {m:.1f}", va="center", fontsize=9, color=INK2)
    if 318 in single:
        for key, name, ls in (("min", "2-OPT single run, best of 100", "--"), ("mean", "2-OPT single run, mean of 100", ":")):
            v = float(single[318][key])
            ax1.axvline(v, color=INK2, linestyle=ls, linewidth=1.2, label=f"{name} ({v:.1f})")
        ax1.legend(loc="lower left", fontsize=8.5, bbox_to_anchor=(0.0, 1.0), ncol=2)
    ax1.set_yticks(ys); ax1.set_yticklabels([lb for _, lb in POLICIES])
    ax1.set_ylim(-0.6, len(POLICIES) - 0.4)
    ax1.set_xlabel("final best tour length (lower is better)")
    ax1.set_title("(a) Final best by 2-OPT policy (n=318, 5 seeds each)", pad=26)
    ax1.grid(axis="y", visible=False)

    grid = np.linspace(0, LIMIT[318], 401)
    for i, (tag, label) in enumerate(POLICIES):
        curves = []
        for r in by.get(tag, []):
            _, t, b, _ = load_log(f"logs/hybrid_n318_{tag}_seed{r['seed']}.csv")
            curves.append((t, b))
        if curves:
            med, _, _ = median_curve(curves, grid)
            ax2.plot(grid, med, color=SERIES[i], label=label.replace("  [adopted]", ""))
    ax2.set_ylim(415, 500)
    ax2.set_xlim(0, LIMIT[318])
    ax2.set_xlabel("time (s)"); ax2.set_ylabel("best tour length (median of seeds)")
    ax2.set_title("(b) Convergence by policy (y-axis clipped at 500)", pad=26)
    ax2.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.42, 1.0))

    fig.tight_layout()
    out = "figures/fig2_policy_n318.png"
    fig.savefig(out); plt.close(fig)
    return out


# ============================================================
# [그림 3] LS_RATE 비교 (n=318) : 점 = seed, 세로 막대 = 평균
# ============================================================
def fig_lsrate():
    rows = read_csv("hybrid_lsrate_n318.csv")
    if not rows:
        return None
    tags = [("ls1.0", "LS_RATE = 1.0"), ("ls0.3", "LS_RATE = 0.3"), ("ls0.1", "LS_RATE = 0.1")]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ys = [2, 1, 0]
    for y, (tag, label) in zip(ys, tags):
        vals = [float(r["best_len"]) for r in rows if r["tag"] == tag]
        if not vals:
            continue
        jitter = np.linspace(-0.12, 0.12, len(vals))
        ax.scatter(vals, [y + j for j in jitter], s=36, color=SERIES[0], edgecolor=SURFACE, linewidth=1, zorder=3)
        m, sd = statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0)
        ax.plot([m, m], [y - 0.28, y + 0.28], color=INK, linewidth=2, zorder=4)
        ax.text(max(vals) + 0.25, y, f"mean {m:.2f}, std {sd:.2f} (n={len(vals)} seeds)",
                va="center", fontsize=9, color=INK2)
    ax.set_yticks(ys); ax.set_yticklabels([lb for _, lb in tags])
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel("final best tour length (lower is better)")
    ax.set_title("LS_RATE comparison, n=318 (200 s)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    out = "figures/fig3_lsrate_n318.png"
    fig.savefig(out); plt.close(fig)
    return out


# ============================================================
# [표] 6.3 비교표 + 6.4 NN 대비 개선율  → tables/table_compare.csv
# [그림 4] NN(start=0) 대비 개선율(%) : 인스턴스별 방법 비교 (공통 기준으로 정규화)
# ============================================================
def stats(vals):
    if not vals:
        return None
    return {"mean": statistics.mean(vals), "min": min(vals),
            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0, "runs": len(vals)}

CLIP_LOW = -12          # 그림 4의 y축 하한 (%). 이보다 나쁜 값은 잘라서 숫자로 표기

def table_and_fig_compare():
    rows_out = []
    for n in INSTANCES:
        hy = stats([float(r["best_len"]) for r in main if int(r["n"]) == n])
        ms = stats([float(r["best_len"]) for r in ms_runs if int(r["n"]) == n])
        pg = stats([float(r["best_len"]) for r in pure_ga if int(r["n"]) == n])
        s1 = single.get(n)
        base = nn0.get(n)
        imp = lambda v: 100 * (base - v) / base if (base and v is not None) else None
        rows_out.append({
            "n": n, "nn0": base,
            "pg_mean": pg["mean"] if pg else None, "pg_runs": pg["runs"] if pg else 0,
            "imp_pg_mean": imp(pg["mean"]) if pg else None,
            "2opt_mean": float(s1["mean"]) if s1 else None, "2opt_min": float(s1["min"]) if s1 else None,
            "ms_mean": ms["mean"] if ms else None, "ms_min": ms["min"] if ms else None,
            "ms_runs": ms["runs"] if ms else 0,
            "hy_mean": hy["mean"] if hy else None, "hy_min": hy["min"] if hy else None,
            "hy_std": hy["std"] if hy else None,
            "imp_2opt_mean": imp(float(s1["mean"])) if s1 else None,
            "imp_ms_mean": imp(ms["mean"]) if ms else None,
            "imp_hy_mean": imp(hy["mean"]) if hy else None,
        })

    fmt = lambda v, d=2: "" if v is None else f"{v:.{d}f}"
    with open("tables/table_compare.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "NN(start=0)", "순수 GA mean", "순수 GA runs", "2-OPT x100 mean", "2-OPT x100 min",
                    "Multi-start mean", "Multi-start min", "Multi-start runs",
                    "Hybrid GA mean", "Hybrid GA min(best)", "Hybrid GA std",
                    "NN대비 순수 GA(%)", "NN대비 2-OPT(%)", "NN대비 Multi-start(%)", "NN대비 Hybrid(%)", "최적값", "Hybrid mean의 최적 대비 gap(%)"])
        for r in rows_out:
            w.writerow([r["n"], fmt(r["nn0"], 4), fmt(r["pg_mean"], 4), r["pg_runs"], fmt(r["2opt_mean"], 4), fmt(r["2opt_min"], 4),
                        fmt(r["ms_mean"], 4), fmt(r["ms_min"], 4), r["ms_runs"],
                        fmt(r["hy_mean"], 4), fmt(r["hy_min"], 4), fmt(r["hy_std"], 4),
                        fmt(r["imp_pg_mean"]), fmt(r["imp_2opt_mean"]), fmt(r["imp_ms_mean"]), fmt(r["imp_hy_mean"]),
                        fmt(OPTIMAL.get(r["n"]), 4),
                        fmt(100 * (r["hy_mean"] - OPTIMAL[r["n"]]) / OPTIMAL[r["n"]], 4) if r["n"] in OPTIMAL and r["hy_mean"] else ""])

    methods = [("imp_pg_mean", "Pure GA, no 2-OPT (mean of 5)", METHOD_COLOR["pg"]),
               ("imp_2opt_mean", "2-OPT single run (mean of 100)", METHOD_COLOR["2opt"]),
               ("imp_ms_mean", "Multi-start 2-OPT (mean of 20)", METHOD_COLOR["ms"]),
               ("imp_hy_mean", "Hybrid GA (mean of 20)", METHOD_COLOR["hy"])]
    methods = [m for m in methods if any(r[m[0]] is not None for r in rows_out)]
    fig, ax = plt.subplots(figsize=(10 if len(methods) > 3 else 9, 3.8))
    x = np.arange(len(INSTANCES))
    width = 0.8 / len(methods)
    for i, (key, label, color) in enumerate(methods):
        vals = [r[key] if r[key] is not None else 0 for r in rows_out]
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, vals, width=width - 0.03, color=color, label=label, edgecolor=SURFACE, linewidth=1)
        if key == "imp_hy_mean":                       # 강조할 Hybrid 값만 직접 표기
            for p, v in zip(pos, vals):
                ax.text(p, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        for p, v in zip(pos, vals):                    # 아래로 잘린 막대(NN보다 많이 나쁜 경우)는 값을 직접 표기
            if v < CLIP_LOW:
                ax.text(p, -0.8, f"{v:.0f}%\n(clipped)", ha="center", va="top", fontsize=7.5, color=INK)
    all_vals = [r[k] for r in rows_out for k, _, _ in methods if r[k] is not None]
    if all_vals and min(all_vals) < CLIP_LOW:          # 극단적인 음수 때문에 나머지가 납작해지지 않게 아래쪽을 자름
        ax.set_ylim(CLIP_LOW, max(all_vals) * 1.15 + 1)
    ax.set_xticks(x); ax.set_xticklabels([f"n={n}" for n in INSTANCES])
    ax.set_ylabel("improvement over NN (start=0), %")
    ax.set_title("Mean improvement over Nearest Neighbor (start=0)", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(methods), fontsize=8.5 if len(methods) > 3 else 9)
    ax.axhline(0, color=MUTED, linewidth=0.8)   # 막대와 겹치지 않게 제목 아래로
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    out = "figures/fig4_improvement_vs_nn.png"
    fig.savefig(out); plt.close(fig)
    return out, rows_out


# ============================================================
# [그림 5] 같은 2-OPT 호출 수에서의 비교 (Multi-start 결과가 있는 인스턴스만)
#   x = 누적 2-OPT 호출 수 (로그 축), y = 그때까지의 best (run들의 중앙값, 범위 음영)
#   Hybrid 누적 호출 = 50(초기) + 20 x 세대  (LS_INIT=True, LS_RATE=1.0)
# ============================================================
def fig_calls(n):
    ms_logs = sorted(glob.glob(f"logs/ms_n{n}_run*.csv"))
    rows = [r for r in main if int(r["n"]) == n]
    if not ms_logs or not rows:
        return None
    K = max(int(r["K"]) for r in ms_runs if int(r["n"]) == n)
    grid = np.unique(np.geomspace(1, K, 300).round())

    hy_curves = []
    for r in rows:
        g, _, b, _ = load_log(f"logs/hybrid_n{n}_ls1.0_seed{r['seed']}.csv")
        calls = [min(50 + 20 * gg, int(r["ls_calls"])) for gg in g]
        hy_curves.append((calls, b))
    ms_curves = []
    for p in ms_logs:
        recs = read_csv(p)
        ms_curves.append(([int(q["k"]) for q in recs], [float(q["best"]) for q in recs]))

    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (curves, label) in enumerate([(ms_curves, f"Multi-start 2-OPT ({len(ms_curves)} runs)"),
                                         (hy_curves, f"Hybrid GA ({len(hy_curves)} seeds)")]):
        med, lo, hi = median_curve(curves, grid)
        color = METHOD_COLOR["ms"] if i == 0 else METHOD_COLOR["hy"]
        ax.fill_between(grid, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(grid, med, color=color, label=label + ": median, range shaded")
    if n in OPTIMAL:
        ax.axhline(OPTIMAL[n], color=INK2, linestyle="--", linewidth=1, label=f"optimal = {OPTIMAL[n]:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("cumulative 2-OPT calls (log scale)")
    ax.set_ylabel("best tour length so far")
    ax.set_title(f"Same number of 2-OPT calls, n={n} (K={K})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = f"figures/fig5_calls_n{n}.png"
    fig.savefig(out); plt.close(fig)
    return out


# ============================================================
# [그림 7] 교차 연산자 PMX vs OX (n=318, seed 0~4) : [실험 5] 결과가 있을 때만
#   (a) 순수 GA, (b) Hybrid — 값의 범위가 많이 달라서 패널을 나눔 (축 공유 X)
# ============================================================
def fig_ox():
    ox = read_csv("hybrid_ox_n318.csv")
    if not ox:
        return None
    pmx_pure = [float(r["best_len"]) for r in read_csv("hybrid_policy_n318.csv") if r["tag"] == "pure_ga"]
    pmx_hy = [float(r["best_len"]) for r in read_csv("hybrid_lsrate_n318.csv")
              if r["tag"] == "ls1.0" and int(r["seed"]) < 5]
    ox_pure = [float(r["best_len"]) for r in ox if r["tag"] == "ox_pure_ga"]
    ox_hy = [float(r["best_len"]) for r in ox if r["tag"] == "ox_ls1.0"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 2.8))
    for ax, title, groups in [(axes[0], "(a) Pure GA (no 2-OPT)", [("PMX", pmx_pure), ("OX", ox_pure)]),
                              (axes[1], "(b) Hybrid GA (init + all children 2-OPT)", [("PMX", pmx_hy), ("OX", ox_hy)])]:
        ys = [1, 0]
        for y, (label, vals) in zip(ys, groups):
            if not vals:
                continue
            jitter = np.linspace(-0.12, 0.12, len(vals))
            ax.scatter(vals, [y + j for j in jitter], s=36, color=SERIES[0] if label == "PMX" else SERIES[1],
                       edgecolor=SURFACE, linewidth=1, zorder=3)
            m = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0
            ax.plot([m, m], [y - 0.28, y + 0.28], color=INK, linewidth=2, zorder=4)
            ax.text(1.01, y, f"{m:.2f} ± {sd:.2f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=9, color=INK2)
        ax.set_yticks(ys); ax.set_yticklabels([g[0] for g in groups])
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlabel("final best tour length")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Crossover: PMX vs OX, n=318 (5 seeds each, mean ± std)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    out = "figures/fig7_crossover_n318.png"
    fig.savefig(out); plt.close(fig)
    return out


# ============================================================
# [그림 6] 인스턴스 좌표 분포 (인스턴스 특성 설명용)
# ============================================================
def fig_instances():
    fig, axes = plt.subplots(1, len(INSTANCES), figsize=(15, 3.2))
    for ax, n in zip(axes, INSTANCES):
        with open(f"cycle.in.{n}") as f:
            lines = [ln.split() for ln in f.read().splitlines() if ln.strip()]
        pts = np.array([[float(x), float(y)] for x, y in lines[1:1 + n]])
        ax.scatter(pts[:, 0], pts[:, 1], s=8 if n > 100 else 14, color=SERIES[0], linewidth=0)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"n={n}")
        ax.tick_params(labelsize=7)
    fig.suptitle("City coordinates of each instance", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    out = "figures/fig6_instances.png"
    fig.savefig(out); plt.close(fig)
    return out


if __name__ == "__main__":
    made = []
    for n in INSTANCES:
        res = fig_convergence(n)
        if res:
            made.append(f"{res[0]}  (대표 seed {res[1]})")
    for fn in (fig_policy, fig_lsrate, fig_instances, fig_ox):
        out = fn()
        if out:
            made.append(out)
    out, rows = table_and_fig_compare()
    made += [out, "tables/table_compare.csv"]
    for n in INSTANCES:
        out = fig_calls(n)
        if out:
            made.append(out)

    done_ms = sorted({int(r["n"]) for r in ms_runs})
    print("생성된 파일:")
    for m in made:
        print("  " + m)
    print(f"Multi-start 결과 반영된 인스턴스: {done_ms if done_ms else '없음 (끝난 뒤 다시 실행하면 그림 4, 5와 표에 추가됨)'}")
