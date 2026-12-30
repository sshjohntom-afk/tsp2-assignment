# TSP Project 2: Hybrid GA + 2-OPT

GA에 2-OPT(꼬인 길을 풀어 주는 지역 탐색)를 결합한 Hybrid GA로 TSP를 풀고, 2-OPT만 여러 번 돌린 방법(Multi-start 2-OPT)과 비교한 과제입니다. [TSP Project 1](https://github.com/sshjohntom-afk/tsp1-assignment)에서 큰 문제를 풀지 못한 점을 고치는 데서 출발했습니다.

진행 시기: 2026년 11월 (과제가 끝난 뒤 12월에 올려서 커밋 날짜와 다릅니다)

## 발표자료

- [TSP Project 2 발표자료 (36쪽)](TSP2_report.pdf)

## 실행 방법

```bash
pip install numpy matplotlib
python exp_2opt.py
python exp_hybrid.py
python plot_results.py
```

| 파일 | 내용 |
|---|---|
| `tsp_core.py` | 메인 코드. GA와 2-OPT (`TSP_GA` 클래스) |
| `exp_2opt.py` | 비교 대상 실험: Greedy, 2-OPT 한 번, Multi-start 2-OPT |
| `exp_hybrid.py` | Hybrid GA 실험: 본 실험, 적용 비율, 적용 방법, 교차 방법 |
| `plot_results.py` | 저장된 결과로 그래프와 비교표 만들기 |
| `cycle.in.*` | 문제 파일 (도시 수, 좌표, 제한 시간) |
| `*.csv`, `tables/`, `figures/` | 실험 결과, 비교표, 그래프 |

- 어떤 실험을 돌릴지는 `exp_2opt.py`, `exp_hybrid.py` 맨 아래의 `RUN` 값으로 고릅니다.
- 이미 끝난 실험은 csv를 보고 건너뜁니다. 처음부터 다시 돌리려면 해당 csv를 다른 곳으로 옮긴 뒤 실행합니다.
- 세대별 기록(`logs/`)은 약 98MB라 올리지 않았습니다. `logs/` 없이 `plot_results.py`를 실행하면 `figures/`의 fig1, fig2가 곡선이 빠진 그림으로 덮어써지므로, 실험을 먼저 실행해야 합니다.

## 방법

토너먼트 선택(크기 5), PMX 교차, Inversion 변이(0.1), 집단 50개, 세대마다 자식 20개. 2-OPT는 처음 집단과 모든 자식에 적용합니다.

공정하게 비교하려고 Multi-start 2-OPT의 2-OPT 실행 횟수를 Hybrid GA와 맞췄습니다.

## 결과

평균 길이입니다. Hybrid GA와 Multi-start는 20번, 2-OPT 한 번은 무작위 출발 100번의 평균입니다.

| 도시 수 | Greedy | 2-OPT 한 번 | Multi-start 2-OPT | **Hybrid GA** | Greedy 대비 |
|---|---|---|---|---|---|
| 50 | 313.95 | 313.95 | 313.95 | **313.95** | 0.00% |
| 100 | 1416.66 | 1182.23 | 1118.41 | **1111.04** | 21.57% |
| 200 | 1354.93 | 1192.83 | 1107.51 | **1074.27** | 20.71% |
| 318 | 540.34 | 464.55 | 436.30 | **422.09** | 21.88% |
| 600 | 1368.39 | 1225.22 | 1159.44 | **1097.02** | 19.83% |

- 도시 200개 이상에서는 Hybrid GA의 가장 나쁜 결과가 Multi-start의 가장 좋은 결과보다 짧았습니다.
- 도시 600개는 제한 시간이 끝날 때까지 계속 좋아지고 있어서, 시간이 더 있으면 결과가 달라질 수 있습니다.

## 실험 환경

Apple M5, 메모리 16GB, macOS 26.7.1, Python 3.14.7
