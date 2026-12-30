import random
import math
import time
import matplotlib.pyplot as plt

# 파라미터 설정 (본인이 원하는 파라미터를 추가로 얼마든지 설정 가능)
params = {
    'MUT_RATE': 0.1,
    'POP_SIZE': 50,
    'NUM_OFFSPRING': 20,
    'SELECTION_PRESS': 5,
    'LS_INIT': True,
    'LS_RATE': 1.0
}

class TSP_GA:
    def __init__(self, file_path, params, seed=0):
        self.params = params
        self.rng = random.Random(seed)
        
        self.cities = []
        self.limit_time = 0
        self.n_cities = 0
        self.ls_calls = 0
        
        self.load_data(file_path)
        self.dist_matrix = self.precompute_distances()

    def load_data(self, file_path):
        """
        입력 형식:
        - 첫 줄: N
        - 다음 N줄: x y
        - 마지막 줄: time_limit (초)
        """
        with open(file_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
        
        # 1) 첫 줄: N
        self.n_cities = int(float(lines[0]))

        # 2) 마지막 줄: time limit
        self.limit_time = float(lines[-1])

        # 3) 좌표 N줄 파싱
        coord_lines = lines[1:1 + self.n_cities]     
        self.cities = []
        for i, ln in enumerate(coord_lines):
            parts = ln.split()
            if len(parts) != 2:
                raise ValueError(f"{i+1}번째 좌표 줄이 'x y' 형식이 아닙니다: '{ln}'")
            x, y = map(float, parts)
            self.cities.append((x, y))

    def precompute_distances(self):        
        matrix = [[0.0] * self.n_cities for _ in range(self.n_cities)]
        for i in range(self.n_cities):
            for j in range(i+1, self.n_cities):
                d = math.sqrt((self.cities[i][0]-self.cities[j][0])**2 + 
                              (self.cities[i][1]-self.cities[j][1])**2)
                matrix[i][j] = d
                matrix[j][i] = d
        return matrix

    def get_fitness(self, chromosome):
        # TODO: 경로의 총 길이를 계산하고, 적합도(역수 등)를 반환
        distance = 0
        for i in range(self.n_cities):
            a = chromosome[i]
            b = chromosome[(i+1) % self.n_cities]  # 마지막 -> 시작 포함
            distance += self.dist_matrix[a][b]
        return distance

    def print_average_fitness(self, population):
        sum_fit = 0
        for i in range(self.params["POP_SIZE"]):
          sum_fit += population[i][1]
        avg = (sum_fit / self.params["POP_SIZE"])

        print("population 평균 fitness:", avg)

    def is_valid(self, chromosome):
        return len(chromosome) == self.n_cities and set(chromosome) == set(range(self.n_cities))

    def greedy_solution(self):
        # TODO: Nearest Neighbor 알고리즘 구현
        # 1. 시작 도시 결정
        # 2. 방문하지 않은 도시 중 가장 가까운 곳 선택 (반복)
        # 3. 마지막에 시작 도시로 복귀
        # 초기 조건을 설정하지 않아 AI의 도움을 받아 코드를 재작성함

        min_len = float("inf")

        for i in range(0, self.n_cities):
            start_city = i
            unvisited = set(range(self.n_cities))
            unvisited.remove(start_city)
            tour = [start_city]
            for _ in range(self.n_cities - 1):
                last_city = tour[-1]
                next_city = min(unvisited, key=lambda city: self.dist_matrix[last_city][city])
                tour.append(next_city)
                unvisited.remove(next_city)

            greedy_len = self.get_fitness(tour)

            if i == 0:
                self.nn0_len = greedy_len

            if greedy_len < min_len:
                min_len = greedy_len
                best_tour = tour
                best_start_city = start_city

        print(best_tour)
        print(f"NN(start=0) 거리: {self.nn0_len:.4f}")                        
        print(f"Best NN(start={best_start_city}) 거리: {min_len:.4f}")
        return best_tour, min_len

    def random_tour(self):
        t = list(range(self.n_cities))
        self.rng.shuffle(t)
        return t

    def sort_population(self, population):                
        population.sort(key=lambda x: x[1])
        return population

    def selection_operater(self, population):
        """
        population: [(chromosome, fitness), ...] (정렬돼있을 수도 있음)
        TODO: 원하는 선택연산 구현(룰렛휠/토너먼트/순위 등)
              선택압(self.params["SELECTION_PRESS"]) 고려
        반환: 부모 chromosome 2개 (mom, dad)
        """
        # 토너먼트 선택 구현
        tournament_size = self.params["SELECTION_PRESS"]
        selected = self.rng.sample(population, tournament_size)
        selected.sort(key=lambda x: x[1])
        mom = selected[0][0]  # 가장 좋은 해 선택

        selected = self.rng.sample(population, tournament_size)
        selected.sort(key=lambda x: x[1])
        dad = selected[0][0]

        return mom, dad

    def crossover_operater(self, mom, dad):
        # TODO: TSP용 교차 연산 구현
        # 단순히 자르는 것이 아니라 순서가 유지되도록 구현해야 함
        """ 처음 구현했던 코드에서 PMX로 어떤식으로 수정해야할지 모르겠어서
            AI의 도움을 받아 코드를 작성함 """
    
        n = self.n_cities

        # ---------- 1) 교차 구간 고르기 ----------
        a, b = self.rng.sample(range(n), 2)      # 서로 다른 위치 2개 뽑기
        start, end = min(a, b), max(a, b)        # 작은 쪽이 start, 큰 쪽이 end (end도 포함)

        # ---------- 2) mom의 구간을 child에 그대로 복사 ----------
        child = [None] * n                       # 빈칸(None)으로 채운 child
        for i in range(start, end + 1):
            child[i] = mom[i]                    # 구간 안은 mom 것을 그대로

        # ---------- 3) dad 구간의 도시들을 child에 넣어주기 ----------
        for i in range(start, end + 1):
            city = dad[i]                        # 지금 넣고 싶은 dad의 도시

            if city in child:                    # mom 구간 복사 때 이미 들어갔으면
                continue                         # 넣을 필요 없으니 넘어감

            # 이 도시가 들어갈 자리 찾기
            pos = i                              # 일단 dad에서의 원래 위치부터 시작
            while start <= pos <= end:           # 그 자리가 구간 안이면 (= mom 도시가 차지 중)
                blocker = mom[pos]               #   그 자리를 차지한 mom의 도시를 보고
                pos = dad.index(blocker)         #   그 도시가 dad에서는 어디 있는지로 이동
            child[pos] = city                    # 구간 밖 빈자리를 찾으면 거기에 넣기

        # ---------- 4) 남은 빈칸은 dad의 같은 위치 값으로 ----------
        for i in range(n):
            if child[i] is None:
                child[i] = dad[i]

        return child

    def mutation_operater(self, chromosome):
        # TODO: TSP용 변이 연산구현
        # 강의자료의 Inversion mutation 을 사용

        a, b = sorted(self.rng.sample(range(self.n_cities), 2))
        chromosome[a:b+1] = chromosome[a:b+1][::-1]

        return chromosome

    def replacement_operator(self, population, offsprings):
        # 처음 코드 작성시 중복을 다수 허용했는데, AI의 도움으로 중복을 제거하고 고유한 해를 우선으로 하도록 수정함
        pop_size = self.params["POP_SIZE"]
        merged = self.sort_population(population + offsprings)

        unique, dups, seen = [], [], set()
        for ch, fit in merged:
            key = round(fit, 6)                  # 리스트는 set에 못 넣으니 tuple로
            if key in seen:
                dups.append((ch, fit))       # 중복은 뒤로 미뤄둠
            else:
                seen.add(key)
                unique.append((ch, fit))

        # 고유한 해 우선, 모자라면 중복으로 채워서 크기를 항상 pop_size로 유지
        return (unique + dups)[:pop_size]

    def two_opt(self, tour, deadline=None):
            self.ls_calls += 1
            n = self.n_cities
            D = self.dist_matrix
            improved = True
    
            while improved:
                improved = False
                for i in range(n - 1):
                    a, b = tour[i], tour[i + 1]
                    for j in range(i + 2, n):
                        if i == 0 and j == n - 1:
                            continue
                        c, d = tour[j], tour[(j + 1) % n]
    
                        delta = (D[a][c] + D[b][d]) - (D[a][b] + D[c][d])
    
                        # TODO: delta < -1e-10 이면
                        #         - tour[i+1 : j+1] 구간 뒤집기
                        #         - improved = True
                        #         - (생각해볼 점) 뒤집고 나면 tour[i+1]이 바뀌어서 b가 틀린 값이 됨
                        #           → 이 i의 j 루프를 break할지, b를 갱신하고 계속할지?
                        if delta < -1e-10:
                            tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                            improved = True
                            break
    
                    # TODO: deadline이 있고 time.time() > deadline이면 바로 반환
                    #         (j마다 체크하면 오버헤드가 크니까 i 단위로 체크)
                    if deadline is not None and time.time() > deadline:
                        return tour, self.get_fitness(tour)
    
            return tour, self.get_fitness(tour)
    """
    def search(self):
        start_time = time.time()
        deadline = start_time + self.limit_time     # 절대 시각 (2-OPT에도 넘겨줄 값)
        self.ls_calls = 0                           # ★ run마다 2-OPT 호출 수 0부터

        generation = 0
        population = []   # [(chromosome, fitness), ...]
        offsprings = []   # [(chromosome, fitness), ...]

        # 1) 초기화: 랜덤하게 해 생성
        for i in range(self.params["POP_SIZE"]):
            ch = self.random_tour()
            fit = self.get_fitness(ch)
            population.append((ch, fit))

        # 정렬(거리 최소화이므로 오름차순)
        population = self.sort_population(population)
        print("initialized population (top 3):")
        for i in range(min(3, len(population))):
            print(f"  {i}: len={population[i][1]:.4f}, tour={population[i][0]}")
        print()

        # 추가 ①: 루프 시작 직전, 기록 초기화 <- AI의 도움으로 추가함
        best_so_far = population[0][1]                 # 지금까지 찾은 최단거리
        self.history = [(0.0, best_so_far)]            # (경과시간, best) 기록 리스트

        # 2) 제한시간 루프 (큰 틀만 제공)        
        while (time.time() - start_time) < self.limit_time:
            generation += 1
            offsprings = []
            # 2-1) 자식 생성
            for _ in range(self.params["NUM_OFFSPRING"]):
                # (a) 선택
                mom_ch, dad_ch = self.selection_operater(population)

                # (b) 교차
                child = self.crossover_operater(mom_ch, dad_ch)

                # (c) 변이 여부 결정
                if self.rng.random() < self.params["MUT_RATE"]:
                    child = self.mutation_operater(child)

                # (d) 유효성 체크(디버깅용)
                # if not self.is_valid(child):
                #     raise ValueError("Invalid tour produced!")

                child_fit = self.get_fitness(child)
                offsprings.append((child, child_fit))

            # 2-2) 대치
            population = self.replacement_operator(population, offsprings)

            # 추가 ②: 대치 직후, best가 좋아졌으면 기록 <- AI의 도움으로 추가함
            if population[0][1] < best_so_far:                         # 더 짧은 경로를 찾았으면
                best_so_far = population[0][1]                         # best 갱신
                elapsed = time.time() - start_time                     # 지금까지 걸린 시간
                self.history.append((elapsed, best_so_far))            # 기록 추가
                print(f"[{elapsed:6.2f}s] gen {generation}: best = {best_so_far:.4f}")

            # 2-3) (선택) 수렴 관찰용 출력
            # if generation % 10 == 0:
                # self.print_average_fitness(population)



        # 최종 출력
        best_ch, best_fit = population[0]
        elapsed = time.time() - start_time
        self.history.append((elapsed, best_fit))       # AI도움 받아 종료 시점 기록 추가

        print("\n탐색이 완료되었습니다.")
        print(f"최종 세대수: {generation}")
        print(f"소요 시간: {elapsed:.3f}s / 제한 시간: {self.limit_time:.3f}s")
        print(f"최종 해 길이(best_len): {best_fit:.4f}")
        print(f"최종 해(best_tour): {best_ch}")
        return best_ch, best_fit
    """

    def avg_len(self, population):
        # population 평균 투어 길이 (세대별 로그용)
        return sum(fit for _, fit in population) / len(population)

    def search(self, verbose=True):
        # ★1 타이머를 함수 맨 처음에 시작 → 초기화 시간도 제한시간에 포함
        start_time = time.time()
        deadline = start_time + self.limit_time     # 절대 시각 (2-OPT에도 넘겨줄 값)
        self.ls_calls = 0                           # ★ run마다 2-OPT 호출 수 0부터

        generation = 0
        population = []

        # 1) 초기화: 랜덤 해 생성
        for _ in range(self.params["POP_SIZE"]):
            ch = self.random_tour()
            if self.params["LS_INIT"]:
                ch, fit = self.two_opt(ch, deadline)
            else:
                fit = self.get_fitness(ch)
            population.append((ch, fit))

        population = self.sort_population(population)

        best_so_far = population[0][1]
        self.history = [(time.time() - start_time, best_so_far)]   # (시간, best): 개선 시점만

        # 2 세대별 로그: (세대, 경과시간, best, avg) → 6.2 그래프용
        self.log = [(0, time.time() - start_time, population[0][1], self.avg_len(population))]

        # 2) 제한시간 루프
        while time.time() < deadline:
            generation += 1
            offsprings = []

            for _ in range(self.params["NUM_OFFSPRING"]):
                # 3 자식 만드는 도중에도 시간 체크 (한 세대가 길어져도 초과 방지)
                if time.time() >= deadline:
                    break

                mom_ch, dad_ch = self.selection_operater(population)

                child = self.crossover_operater(mom_ch, dad_ch)
                
                if self.rng.random() < self.params["MUT_RATE"]:
                    child = self.mutation_operater(child)

                if self.rng.random() < self.params["LS_RATE"]:
                    child, child_fit = self.two_opt(child, deadline)
                else:
                    child_fit = self.get_fitness(child)
                offsprings.append((child, child_fit))

            # 4 자식이 하나라도 있을 때만 대치 (시간 끝나서 0개일 수 있음)
            if offsprings:
                population = self.replacement_operator(population, offsprings)

            elapsed = time.time() - start_time
            self.log.append((generation, elapsed, population[0][1], self.avg_len(population)))

            if population[0][1] < best_so_far:
                best_so_far = population[0][1]
                self.history.append((elapsed, best_so_far))
                if verbose:
                    print(f"[{elapsed:6.2f}s] gen {generation}: best = {best_so_far:.4f}")

        # 최종 결과
        best_ch, best_fit = population[0]
        elapsed = time.time() - start_time
        self.history.append((elapsed, best_fit))
        self.generations = generation              

        if verbose:
            print(f"\n세대수: {generation} | 소요: {elapsed:.3f}s / 제한: {self.limit_time:.3f}s")
            print(f"best_len: {best_fit:.4f} | 2-OPT 호출: {self.ls_calls}")
        return best_ch, best_fit

        
if __name__ == "__main__":
    """
    # seed별로 GA를 여러 번 돌려서 결과를 비교하고, 개선율을 계산하는 코드를 AI의 도움을 받아 코드를 수정하였음
    import statistics

    FILE = "cycle.in.600"
    SEEDS = range(5)                                   # seed 0~4

    # greedy는 무작위성이 없어서 seed와 무관 → 루프 밖에서 한 번만 계산
    base = TSP_GA(FILE, params=params, seed=0)
    _, greedy_len = base.greedy_solution()

    ga_results = []      # seed별 GA 최종 거리
    improves = []        # seed별 개선율(%)
    histories = []       # seed별 GA 탐색 과정 기록
    t_bests = []         # seed별 최종 best 도달 시간
    t_greedys = []       # seed별 Greedy 돌파 시간
    
    for seed in SEEDS:
        tsp = TSP_GA(FILE, params=params, seed=seed)
        _, ga_len = tsp.search()

        improve = (greedy_len - ga_len) / greedy_len * 100   # 개선율(%)
        ga_results.append(ga_len)
        improves.append(improve)
        histories.append(tsp.history)                        # 탐색 과정 기록

        # 최종 best 도달 시간을 기록하고 싶어서 AI의 도움을 받아 아래 코드를 추가함
        t_bests.append(next(t for t, b in tsp.history if b == ga_len))
        t_greedys.append(next((t for t, b in tsp.history if b < greedy_len), None))
    
    # ---------- seed별 결과표 ----------
    print("\n" + "=" * 45)
    print(f"{FILE} | Greedy(start=0) = {greedy_len:.4f}")
    
    print("=" * 45)
    print(f"{'seed':>4} | {'GA best':>10} | {'개선율(%)':>8}")
    print("-" * 45)
    for seed, ga_len, imp in zip(SEEDS, ga_results, improves):
        print(f"{seed:>4} | {ga_len:>10.4f} | {imp:>8.2f}")
    print("-" * 45)

    # ---------- 요약 통계 ----------
    print(f"GA 평균 ± 표준편차 : {statistics.mean(ga_results):.4f} ± {statistics.stdev(ga_results):.4f}")
    print(f"개선율 평균 ± 표준편차: {statistics.mean(improves):.2f} ± {statistics.stdev(improves):.2f} %")
    print(f"GA best / worst   : {min(ga_results):.4f} / {max(ga_results):.4f}")

    # 시간 요약: 제한시간 대비 %도 같이 <- AI의 도움을 받아 아래 코드를 추가함
    mean_tb = statistics.mean(t_bests)
    print(f"best 도달 평균        : {mean_tb:.2f}s (제한시간의 {mean_tb / base.limit_time * 100:.1f}%)")

    beat = [t for t in t_greedys if t is not None]          # Greedy를 이긴 seed만
    if beat:
        print(f"Greedy 돌파 평균      : {statistics.mean(beat):.2f}s ({len(beat)}/{len(SEEDS)} seed 돌파)")
    else:
        print(f"Greedy 돌파           : 0/{len(SEEDS)} seed (모두 Greedy보다 못함)")
    

    # ---------- 추가: 수렴곡선 겹쳐 그리기 ----------
    plt.figure(figsize=(8, 5))

    for seed, hist in zip(SEEDS, histories):
        times = [t for t, _ in hist]
        bests = [b for _, b in hist]
        plt.step(times, bests, where="post", label=f"seed {seed}")   # 색은 자동으로 다르게

    # 기준선: Greedy(start=0)
    plt.axhline(greedy_len, color="gray", linestyle="--", label="Greedy (start=0)")

    if tsp.n_cities <= 21:                                 # 작은 인스턴스만 로그 축
        plt.xscale("symlog", linthresh=0.001)              # 초반 급하강이 보이도록
    plt.xlabel("time (s)")
    plt.ylabel("best tour length")
    plt.title(f"{FILE} convergence (5 seeds)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(f"{FILE.split('.')[0]}_convergence.png", dpi=200)   # PPT용 이미지 저장
    plt.show()
    """
    # ===== [테스트] 뼈대 수정한 GA 1회 실행 =====
    tsp = TSP_GA("cycle.in.600", params, seed=0)
    best_ch, best_fit = tsp.search()
    print(f"log 길이: {len(tsp.log)}, 마지막 log: {tsp.log[-1]}")
    print(f"유효: {tsp.is_valid(best_ch)}")