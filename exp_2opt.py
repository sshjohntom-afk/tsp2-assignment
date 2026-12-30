# ============================================================
# exp_2opt.py : Baseline 실험 모음
#   - Baseline A : NN(start=0), best NN
#   - Baseline B-(a) : 2-OPT 1회 x 100
#   - Baseline B-(b) : Multi-start 2-OPT x 20 (K = Hybrid GA의 평균 2-OPT 호출 수)
# TSP_GA 클래스는 복붙하지 않고 tsp_core.py에서 불러와서 씀
# ============================================================
import csv
import os
import random
import statistics
import time

from tsp_core import TSP_GA, params

FILES = ["cycle.in.50", "cycle.in.100", "cycle.in.200",
         "cycle.in.318", "cycle.in.600"]


def run_single_2opt(file_path, n_runs=100):
    """
    Baseline B-(a): 랜덤 투어 1개 생성 → 2-OPT(로컬 최적까지) 를 n_runs번 반복
    - seed 0 ~ n_runs-1 각각 다른 랜덤 투어에서 시작
    - 매 회 결과를 csv에 한 줄씩 저장
    반환: (n, mean, min, std, 평균 시간)
    """
    # 거리 행렬은 인스턴스당 한 번만 계산 (100번 다시 만들 필요 없음)
    tsp = TSP_GA(file_path, params, seed=0)
    n = tsp.n_cities
    csv_path = f"2opt_single_n{n}.csv"

    lens, times = [], []
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "n", "init_len", "final_len", "time_s"])

        for seed in range(n_runs):
            # seed마다 rng를 새로 만들어서 '재현 가능한' 서로 다른 랜덤 투어 생성
            tsp.rng = random.Random(seed)
            tour = tsp.random_tour()
            init_len = tsp.get_fitness(tour)

            # 2-OPT 실행 (deadline 없음 → 개선이 없을 때까지 = 로컬 최적)
            t0 = time.perf_counter()
            tour, final_len = tsp.two_opt(tour)
            elapsed = time.perf_counter() - t0

            # 순열이 깨지지 않았는지 매번 확인 (깨지면 바로 멈춤)
            assert tsp.is_valid(tour), f"seed {seed}: invalid tour"

            writer.writerow([seed, n, f"{init_len:.4f}", f"{final_len:.4f}", f"{elapsed:.6f}"])
            f.flush()                      # 중간에 멈춰도 여기까지는 파일에 남음

            lens.append(final_len)
            times.append(elapsed)

    mean_len = statistics.mean(lens)
    min_len = min(lens)
    std_len = statistics.stdev(lens)
    mean_t = statistics.mean(times)

    print(f"[n={n}] 2-OPT 1회 x {n_runs}: "
          f"mean={mean_len:.2f}, min={min_len:.2f}, std={std_len:.2f}, "
          f"평균 시간={mean_t:.4f}s")
    return n, mean_len, min_len, std_len, mean_t


# ------------------------------------------------------------
# Baseline A + B-(a)
# ------------------------------------------------------------
def exp_baselines():
    # ===== Baseline A: NN(start=0) + best NN (기존 greedy_solution 그대로 사용) =====
    # greedy_solution()은 모든 시작점을 돌고 best NN을 반환, start=0 값은 self.nn0_len에 저장됨
    with open("nn_start0.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "nn0_len", "best_nn_len"])
        for fp in FILES:
            tsp = TSP_GA(fp, params, seed=0)
            _, best_nn_len = tsp.greedy_solution()
            writer.writerow([tsp.n_cities, f"{tsp.nn0_len:.4f}", f"{best_nn_len:.4f}"])

    # ===== Baseline B-(a): 2-OPT 1회 x 100 =====
    with open("2opt_single_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "mean", "min", "std", "mean_time_s"])
        for fp in FILES:
            n, m, mn, sd, t = run_single_2opt(fp, n_runs=100)
            writer.writerow([n, f"{m:.4f}", f"{mn:.4f}", f"{sd:.4f}", f"{t:.6f}"])


# ------------------------------------------------------------
# Baseline B-(b): Multi-start 2-OPT
#   1회 실행 = (랜덤 투어 → 2-OPT 로컬 최적) 을 K번 반복하고 그중 가장 짧은 해를 선택
#   K = 같은 인스턴스에서 Hybrid GA 20 seeds의 평균 2-OPT 호출 수 (hybrid_main_summary.csv)
#   → GA와 Multi-start가 '같은 횟수의 2-OPT'를 쓰도록 맞춤 (과제 9.2)
#   시간 제한이 아니라 '횟수' 기준이라 병렬로 돌려도 결과가 바뀌지 않음
# ------------------------------------------------------------
MS_RUNS = 20
MS_SEED_BASE = 1000      # 2-OPT 1회 실험(seed 0~99)과 겹치지 않게 run r은 seed 1000+r 사용


def load_K(summary_csv="hybrid_main_summary.csv"):
    # 인스턴스별 K = Hybrid GA 평균 ls_calls (반올림)
    with open(summary_csv) as f:
        return {int(r["n"]): round(float(r["mean_ls_calls"])) for r in csv.DictReader(f)}


def multistart_once(task):
    """
    Multi-start 2-OPT 1회 실행 (병렬 작업 단위라 함수 하나로 독립적으로 동작)
    task = (file_path, K, run)
    반환: 결과 dict (best 길이, 걸린 시간, 개선 기록 등)
    """
    file_path, K, run = task
    tsp = TSP_GA(file_path, params, seed=0)
    tsp.rng = random.Random(MS_SEED_BASE + run)      
    tsp.ls_calls = 0

    best_len, best_tour = float("inf"), None
    trace = []                                       
    t0 = time.perf_counter()
    for k in range(1, K + 1):
        tour = tsp.random_tour()                     
        tour, length = tsp.two_opt(tour)             
        if length < best_len:                        
            best_len, best_tour = length, tour[:]
            trace.append((k, best_len))
    elapsed = time.perf_counter() - t0

    assert tsp.is_valid(best_tour), f"{file_path} run {run}: invalid tour"
    assert tsp.ls_calls == K                         
    return {"n": tsp.n_cities, "run": run, "K": K, "best": best_len,
            "time": elapsed, "trace": trace}


def exp_multistart(files=FILES, runs=range(MS_RUNS), workers=None,
                   summary_csv="multistart_runs.csv", K_override=None):
    """
    모든 인스턴스 × runs 를 병렬로 실행
    - workers : 동시에 돌릴 프로세스 수 (None이면 CPU 코어 수)
    - 이미 csv에 있는 (n, run)은 건너뜀 → 중간에 멈춰도 다시 실행하면 이어서 진행
    - 오래 걸리는 큰 인스턴스부터 넣어서 마지막에 혼자 남는 작업이 없게 함
    """
    from multiprocessing import Pool

    K_of = K_override or load_K()
    done = set()
    if os.path.exists(summary_csv):
        with open(summary_csv) as f:
            done = {(int(r["n"]), int(r["run"])) for r in csv.DictReader(f)}

    tasks = []
    for fp in files:
        with open(fp) as f:
            n = int(float(f.readline()))
        for r in runs:
            if (n, r) not in done:
                tasks.append((fp, K_of[n], r))
    tasks.sort(key=lambda t: -int(t[0].split(".")[-1]))     # 큰 n부터
    print(f"Multi-start: 남은 작업 {len(tasks)}개 (이미 완료 {len(done)}개), workers={workers or os.cpu_count()}")

    os.makedirs("logs", exist_ok=True)
    write_header = not os.path.exists(summary_csv)
    t_start = time.time()
    with Pool(processes=workers) as pool, open(summary_csv, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["n", "run", "K", "best_len", "time_s"])
        # 끝나는 순서대로 받아서 바로 저장
        for i, res in enumerate(pool.imap_unordered(multistart_once, tasks), 1):
            writer.writerow([res["n"], res["run"], res["K"], f"{res['best']:.4f}", f"{res['time']:.2f}"])
            f.flush()
            with open(f"logs/ms_n{res['n']}_run{res['run']}.csv", "w", newline="") as g:
                w = csv.writer(g)
                w.writerow(["k", "best"])                 # k번째 2-OPT 시도까지의 best
                w.writerows([[k, f"{b:.4f}"] for k, b in res["trace"]])
            print(f"[{i}/{len(tasks)}] n={res['n']} run={res['run']} best={res['best']:.2f} "
                  f"({res['time']:.0f}s, 누적 {(time.time()-t_start)/60:.1f}분)")

    summarize_multistart(summary_csv)


def summarize_multistart(summary_csv="multistart_runs.csv", out_csv="multistart_summary.csv"):
    with open(summary_csv) as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        groups.setdefault(int(r["n"]), []).append(r)
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "runs", "K", "best", "mean", "std", "worst", "mean_time_s"])
        print(f"\n===== {summary_csv} 요약 =====")
        for n, rs in sorted(groups.items()):
            b = [float(r["best_len"]) for r in rs]
            sd = statistics.stdev(b) if len(b) > 1 else 0.0
            t = statistics.mean(float(r["time_s"]) for r in rs)
            writer.writerow([n, len(b), rs[0]["K"], f"{min(b):.4f}", f"{statistics.mean(b):.4f}",
                             f"{sd:.4f}", f"{max(b):.4f}", f"{t:.2f}"])
            print(f"n={n:>3} runs={len(b):>2} K={rs[0]['K']:>6} best={min(b):.2f} "
                  f"mean={statistics.mean(b):.2f} std={sd:.2f} | 1회 평균 {t:.0f}s")


if __name__ == "__main__":
    # 돌릴 실험 고르기: "multistart"
    RUN = "multistart"
    WORKERS = None      # None = CPU 코어 수만큼 동시에 실행

    if RUN == "baselines":
        exp_baselines()
    elif RUN == "multistart":
        exp_multistart(workers=WORKERS)
