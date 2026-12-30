# ============================================================
# exp_hybrid.py : Hybrid GA 실험 모음
#   [실험 1] LS_RATE 비교 (완료)     : n=318, LS_RATE 1.0/0.3/0.1
#   [실험 2] 본 실험 (20 seeds)      : 5개 인스턴스, 최종 설정(LS_INIT=True, LS_RATE=1.0)
#   [실험 3] 2-OPT 적용 정책 비교     : n=318, 정책 ③④⑤⑥ × seed 5개 (완료)
#   [실험 4] 순수 GA 전 인스턴스      : n=50/100/200/600 × seed 5개 (318은 실험 3 결과 재사용)
#   [실험 5] 교차 연산자 PMX vs OX    : n=318, (순수 GA / Hybrid) × OX × seed 5개 (PMX는 기존 결과)
# TSP_GA 클래스는 tsp_core.py에서 불러오고, 파라미터는 복사본만 바꿔서 사용
# 실행할 실험은 맨 아래 RUN 값으로 선택
# ============================================================
import csv
import os
import statistics
import time

from tsp_core import TSP_GA, params


class EliteTSP(TSP_GA):
    """
    [정책 ⑥] elite 자식에게만 2-OPT 적용
    - 세대마다 만들어진 자식 중 길이가 짧은 상위 ELITE_K개에만 2-OPT를 걸고 나머지는 그대로 대치에 참여
    - tsp_core.py는 수정하지 않고, 상속으로 '대치 직전'에 끼어드는 방식으로 구현
    - LS_RATE=0으로 두면 search() 안에서는 자식 2-OPT가 일어나지 않으므로, 2-OPT는 여기서만 일어남
    """
    def search(self, verbose=True):
        # 부모 search()의 deadline은 지역변수라 밖에서 못 보므로, 같은 값을 여기서 미리 계산해 둠
        self._deadline = time.time() + self.limit_time
        return super().search(verbose)

    def replacement_operator(self, population, offsprings):
        k = self.params["ELITE_K"]
        offsprings.sort(key=lambda x: x[1])                  # 자식을 길이 오름차순 정렬
        for idx in range(min(k, len(offsprings))):           # 상위 k개만 2-OPT
            ch, _ = offsprings[idx]
            offsprings[idx] = self.two_opt(ch, self._deadline)   # (tour, len) 으로 교체
        return super().replacement_operator(population, offsprings)   # 대치는 원래 방식 그대로


class OXTSP(TSP_GA):
    """
    [실험 5] 교차 연산자만 PMX → OX(Order Crossover)로 바꾼 버전
    - tsp_core.py는 수정하지 않고, crossover_operater만 덮어씀 (나머지는 전부 같음)
    - OX: mom의 구간 [start, end]를 그대로 복사하고,
          나머지 자리는 dad를 (end+1)부터 한 바퀴 돌면서 아직 안 쓴 도시를 '순서대로' 채움
      → PMX(절대 위치 보존)와 달리 dad의 상대 순서(= 인접 관계)를 보존
    """
    def crossover_operater(self, mom, dad):
        n = self.n_cities
        a, b = self.rng.sample(range(n), 2)
        start, end = min(a, b), max(a, b)

        child = [None] * n
        child[start:end + 1] = mom[start:end + 1]        # 1) mom 구간 복사
        used = set(mom[start:end + 1])

        pos = (end + 1) % n                              # 2) 채울 위치: 구간 바로 뒤부터
        for k in range(n):                               # 3) dad를 구간 뒤부터 한 바퀴
            city = dad[(end + 1 + k) % n]
            if city not in used:                         #    아직 없는 도시만, dad 순서대로
                child[pos] = city
                used.add(city)
                pos = (pos + 1) % n
        return child


def done_seeds(summary_csv, n, tag):
    # 이미 끝난 (n, tag, seed) 조합 → 중간에 멈춘 뒤 다시 실행하면 끝난 seed는 건너뜀
    if not os.path.exists(summary_csv):
        return set()
    with open(summary_csv) as f:
        return {int(r["seed"]) for r in csv.DictReader(f) if int(r["n"]) == n and r["tag"] == tag}


def n_of(file_path):
    # 인스턴스 파일 첫 줄의 N (객체를 안 만들고 빠르게 확인)
    with open(file_path) as f:
        return int(float(f.readline()))


def run_hybrid(file_path, p, seeds, tag, summary_csv, cls=TSP_GA):
    """
    Hybrid GA를 seed별로 실행하고 결과를 저장
    - file_path   : 인스턴스 파일
    - p           : 이번 실험에 쓸 파라미터 (params의 복사본)
    - seeds       : 돌릴 seed 목록 (이미 끝난 seed는 자동으로 건너뜀)
    - tag         : 실험 이름 (예: 'ls1.0') → csv와 로그 파일 이름에 사용
    - summary_csv : seed별 결과를 한 줄씩 추가할 csv
    - cls         : 사용할 클래스 (기본 TSP_GA, 정책 ⑥은 EliteTSP)
    반환: 이번에 돌린 seed들의 best 길이 리스트
    """
    os.makedirs("logs", exist_ok=True)
    skip = done_seeds(summary_csv, n_of(file_path), tag)
    results = []

    for seed in seeds:
        if seed in skip:
            print(f"[{file_path} {tag} seed={seed}] 이미 완료 → 건너뜀")
            continue

        tsp = cls(file_path, p, seed=seed)
        best_ch, best_fit = tsp.search(verbose=False)
        assert tsp.is_valid(best_ch), f"seed {seed}: invalid tour"

        n = tsp.n_cities
        final_avg = tsp.log[-1][3]                                    # 마지막 세대 population 평균
        t_best = next(t for t, b in tsp.history if b == best_fit)     # 최종 best를 처음 찾은 시각
        elapsed = tsp.history[-1][0]                                  # 실제 종료 시각

        # seed별 결과 1줄 추가 (중간에 멈춰도 끝난 seed는 남음)
        write_header = not os.path.exists(summary_csv)
        with open(summary_csv, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["n", "tag", "LS_RATE", "seed", "best_len", "final_avg",
                                 "generations", "ls_calls", "t_best_s", "elapsed_s"])
            writer.writerow([n, tag, p["LS_RATE"], seed, f"{best_fit:.4f}", f"{final_avg:.4f}",
                             tsp.generations, tsp.ls_calls, f"{t_best:.2f}", f"{elapsed:.2f}"])

        # 세대별 로그 (gen, time, best, avg) → 수렴 그래프용
        with open(f"logs/hybrid_n{n}_{tag}_seed{seed}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["gen", "time_s", "best", "avg"])
            for gen, t, b, a in tsp.log:
                writer.writerow([gen, f"{t:.4f}", f"{b:.4f}", f"{a:.4f}"])

        results.append(best_fit)
        print(f"[n={n} {tag} seed={seed}] best={best_fit:.2f}, avg={final_avg:.2f}, "
              f"gen={tsp.generations}, ls_calls={tsp.ls_calls}, "
              f"best 도달={t_best:.1f}s / {elapsed:.1f}s")

    if len(results) > 1:
        print(f"  → {tag} (이번 실행분): mean={statistics.mean(results):.2f}, "
              f"std={statistics.stdev(results):.2f}, best={min(results):.2f}\n")
    return results


def summarize(summary_csv, out_csv):
    # summary_csv 전체를 (n, tag)별로 묶어서 best/mean/std, 평균 ls_calls 등을 정리
    with open(summary_csv) as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        groups.setdefault((int(r["n"]), r["tag"]), []).append(r)

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "tag", "runs", "best", "mean", "std", "worst",
                         "mean_generations", "mean_ls_calls", "mean_t_best_s"])
        print(f"\n===== {summary_csv} 요약 =====")
        for (n, tag), rs in sorted(groups.items()):
            b = [float(r["best_len"]) for r in rs]
            sd = statistics.stdev(b) if len(b) > 1 else 0.0
            gen = statistics.mean(int(r["generations"]) for r in rs)
            ls = statistics.mean(int(r["ls_calls"]) for r in rs)
            tb = statistics.mean(float(r["t_best_s"]) for r in rs)
            writer.writerow([n, tag, len(b), f"{min(b):.4f}", f"{statistics.mean(b):.4f}", f"{sd:.4f}",
                             f"{max(b):.4f}", f"{gen:.1f}", f"{ls:.1f}", f"{tb:.2f}"])
            print(f"n={n:>3} {tag:<10} runs={len(b):>2} best={min(b):.2f} mean={statistics.mean(b):.2f} "
                  f"std={sd:.2f} | 평균 ls_calls={ls:.0f}")


# ------------------------------------------------------------
# [실험 1] LS_RATE 비교
# ------------------------------------------------------------
def exp_lsrate():
    FILE = "cycle.in.318"
    SEEDS = [3, 4, 5, 6, 7]
    for ls_rate in [1.0, 0.1]:
        p = dict(params, LS_RATE=ls_rate)          # 원본 params는 그대로, LS_RATE만 바꾼 복사본
        run_hybrid(FILE, p, SEEDS, tag=f"ls{ls_rate}", summary_csv="hybrid_lsrate_n318.csv")


# ------------------------------------------------------------
# [실험 2] 본 실험: 최종 설정(LS_INIT=True, LS_RATE=1.0) × 20 seeds
#   - n=318 seed 0~7은 [실험 1]에서 같은 설정으로 돌린 결과를 그대로 가져와 재사용
# ------------------------------------------------------------
MAIN_FILES = ["cycle.in.50", "cycle.in.100", "cycle.in.200", "cycle.in.318", "cycle.in.600"]

def exp_main(files=MAIN_FILES, seeds=range(20), summary_csv="hybrid_main.csv"):
    p = dict(params, LS_INIT=True, LS_RATE=1.0)
    tag = "ls1.0"

    # n=318 seed 0~7 재사용: 본 실험 csv가 처음 만들어질 때 한 번만 복사
    if not os.path.exists(summary_csv) and os.path.exists("hybrid_lsrate_n318.csv"):
        with open("hybrid_lsrate_n318.csv") as f:
            reuse = [r for r in csv.DictReader(f) if r["tag"] == tag]
        with open(summary_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(reuse[0].keys()))
            writer.writeheader()
            writer.writerows(reuse)
        print(f"n=318 {tag} 기존 결과 {len(reuse)}개 재사용")

    for fp in files:
        run_hybrid(fp, p, seeds, tag=tag, summary_csv=summary_csv)

    summarize(summary_csv, "hybrid_main_summary.csv")   # mean_ls_calls → Multi-start의 K


# ------------------------------------------------------------
# [실험 3] 2-OPT 적용 정책 비교: n=318 × seed 0~4
#   ① 초기+모든 자식(ls1.0), ② 초기+자식 10%(ls0.1) → [실험 1] 결과 재사용
#   ③ 초기에만 / ④ 자식에만 / ⑤ 순수 GA / ⑥ 초기 + elite 자식 2개(=자식의 10%, ②와 2-OPT 횟수 같음)
# ------------------------------------------------------------
POLICIES = [
    # (tag,          LS_INIT, LS_RATE, 클래스)
    ("init_only",    True,    0.0,     TSP_GA),
    ("child_only",   False,   1.0,     TSP_GA),
    ("pure_ga",      False,   0.0,     TSP_GA),
    ("elite2",       True,    0.0,     EliteTSP),
]

def exp_policy(file_path="cycle.in.318", seeds=range(5), summary_csv="hybrid_policy_n318.csv"):
    for tag, ls_init, ls_rate, cls in POLICIES:
        p = dict(params, LS_INIT=ls_init, LS_RATE=ls_rate, ELITE_K=2)
        run_hybrid(file_path, p, seeds, tag=tag, summary_csv=summary_csv, cls=cls)
    summarize(summary_csv, "hybrid_policy_summary.csv")


# ------------------------------------------------------------
# [실험 4] 순수 GA (2-OPT 없음) 전 인스턴스
#   n=318은 [실험 3]의 pure_ga 결과(seed 0~4)를 그대로 재사용
# ------------------------------------------------------------
def exp_pure_ga(files=("cycle.in.50", "cycle.in.100", "cycle.in.200", "cycle.in.600"),
                seeds=range(5), summary_csv="hybrid_pure_ga.csv"):
    p = dict(params, LS_INIT=False, LS_RATE=0.0)
    tag = "pure_ga"
    if not os.path.exists(summary_csv) and os.path.exists("hybrid_policy_n318.csv"):
        with open("hybrid_policy_n318.csv") as f:
            reuse = [r for r in csv.DictReader(f) if r["tag"] == tag]
        if reuse:
            with open(summary_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(reuse[0].keys()))
                writer.writeheader()
                writer.writerows(reuse)
            print(f"n=318 {tag} 기존 결과 {len(reuse)}개 재사용")
    for fp in files:
        run_hybrid(fp, p, seeds, tag=tag, summary_csv=summary_csv)
    summarize(summary_csv, "hybrid_pure_ga_summary.csv")


# ------------------------------------------------------------
# [실험 5] 교차 연산자 PMX vs OX (n=318, seed 0~4) : PPT 15번용
#              PMX (기존 결과)                 OX (이번에 실행)
#   순수 GA    hybrid_policy_n318 'pure_ga'     'ox_pure_ga'
#   Hybrid     hybrid_lsrate_n318 'ls1.0'       'ox_ls1.0'
# ------------------------------------------------------------
def exp_ox(file_path="cycle.in.318", seeds=range(5), summary_csv="hybrid_ox_n318.csv"):
    for tag, ls_init, ls_rate in [("ox_pure_ga", False, 0.0), ("ox_ls1.0", True, 1.0)]:
        p = dict(params, LS_INIT=ls_init, LS_RATE=ls_rate)
        run_hybrid(file_path, p, seeds, tag=tag, summary_csv=summary_csv, cls=OXTSP)
    summarize(summary_csv, "hybrid_ox_summary.csv")


if __name__ == "__main__":
    # 돌릴 실험 고르기: "pure_ga" | "ox" | "extra"(= pure_ga 다음 ox, 약 96분)
    #   ("lsrate", "main", "policy"는 완료)
    # 주의: GA 실험은 시간 제한 기준이라 두 개를 동시에(병렬로) 돌리지 말 것
    RUN = "ox"

    if RUN == "lsrate":
        exp_lsrate()
    elif RUN == "main":
        exp_main()
    elif RUN == "policy":
        exp_policy()
    elif RUN == "pure_ga":
        exp_pure_ga()
    elif RUN == "ox":
        exp_ox()
    elif RUN == "extra":
        exp_pure_ga()
        exp_ox()
