# 🏗 Architecture & Methodology

> Korean Corporate Credit Survival Analysis

---

## 📐 프로젝트 구조

```
credit-survival-analysis/
├── src/credit_surv/
│   ├── __init__.py
│   ├── data_loader.py    # DART/KED 데이터 로드 + 합성 생존데이터
│   └── models.py          # KM/Cox/AFT/RSF, C-index, IPCW Brier
├── notebooks/
│   └── 01_credit_survival.ipynb
├── data/
├── tests/
└── docs/
```

---

## 📚 모형 비교 (DeepSurv는 로드맵)

| 모형 | 형태 | 가정 | 장점 | 단점 |
|------|------|------|------|------|
| **Kaplan-Meier** | 비모수 | 없음 | 시각적, 그룹 비교 | 공변량 ✗ |
| **Cox PH** | 준모수 | 비례위험 | 해석력 ↑, HR 직관적 | 비선형 ✗ |
| **AFT (Weibull)** | 모수 | 분포 가정 | 외삽 가능 | 분포 오설정 시 편향 |
| **RSF** | ML | 없음 | 비선형, 자동 상호작용 | 해석은 OOB 순열 중요도로 보완 |
| **DeepSurv** (로드맵) | DL | 없음 | 고차원 데이터, 표현학습 | 데이터 多 필요, 블랙박스 |

---

## 🔍 Cox PH 핵심 수식

$$h(t|x) = h_0(t) \cdot \exp(\beta_1 x_1 + \beta_2 x_2 + \cdots + \beta_p x_p)$$

- $h_0(t)$: baseline hazard (비특정)
- $\exp(\beta_k)$: **Hazard Ratio (HR)** — 공변량 $x_k$가 1단위 증가할 때 위험 배수
- $\text{HR} > 1$: 위험 증가, $\text{HR} < 1$: 위험 감소

**해석 예시**:
- HR(부채비율) = 1.65 → 부채비율 1단위 ↑ = 부도 위험 65% ↑
- HR(ROA) = 0.72 → ROA 1단위 ↑ = 부도 위험 28% ↓

---

## 📊 평가 지표

### Concordance Index (C-index)

$$C = \frac{\#\{(i,j) : T_i < T_j, \hat{S}_i(T_i) < \hat{S}_j(T_i)\}}{\#\{(i,j) : T_i < T_j\}}$$

- 0.5: 무작위 예측
- 0.7+: 양호
- 0.8+: 매우 우수

생존 데이터의 ROC-AUC와 유사한 역할.

---

## 🧮 구현 세부

### Cox PH
- Breslow 부분우도의 그래디언트·헤시안을 위험집합 누적합으로 O(n log n)에 계산하고 `trust-exact`로 최적화.
- 표준오차 = 관측 정보행렬 역행렬의 대각 제곱근.
- 기저 누적위험: $\hat H_0(t)=\sum_{t_i\le t} d_i / \sum_{j\in R(t_i)} e^{x_j'\hat\beta}$ (Breslow).

### 비례위험 검정 (Grambsch & Therneau 1994)
척도화 Schoenfeld 잔차 $r^*_k = d\,V\,r_k$ 와 변환시간 $g(t_k)$ 에 대해
$$T_j = \frac{\big(\sum_k (g_k-\bar g)\,r^*_{kj}\big)^2}{d\,V_{jj}\sum_k (g_k-\bar g)^2} \sim \chi^2_1$$

### AFT
$\log T = \beta_0 + x'\beta + \sigma\varepsilon$, ε는 최소극치(Weibull)·정규·로지스틱. 검열을 포함한 완전우도를 해석적 그래디언트로 최대화하고, 그래디언트의 중심차분으로 헤시안을 구한다. Weibull AFT는 형상 $k=1/\sigma$ 인 Weibull PH와 동치이며 $\beta_{AFT}=-\beta_{PH}/k$.

### Random Survival Forest (Ishwaran et al. 2008)
부트스트랩 표본마다 무작위 변수 부분집합(√p)과 후보 분할점(nsplit=10) 중 로그순위 통계량이 최대인 분할을 고른다. 잎은 Nelson-Aalen 누적위험을 저장하고, 앙상블 평균 CHF의 합(ensemble mortality)을 위험점수로 쓴다. OOB 표본으로 C-index와 순열 중요도를 계산한다.

### IPCW Brier score (Graf et al. 1999)
$$BS(t)=\frac1n\sum_i\Big[\frac{\hat S(t|x_i)^2\,1(T_i\le t,\delta_i=1)}{\hat G(T_i)}+\frac{(1-\hat S(t|x_i))^2\,1(T_i>t)}{\hat G(t)}\Big]$$
$\hat G$는 검열분포의 Kaplan-Meier 추정.

---

## 🚧 향후 확장

- [ ] Time-varying covariates (재무비율의 시계열 변화 반영)
- [ ] Competing risks (부도 vs 합병 vs 청산)
- [ ] Multi-state models (정상 → BBB → 부도 단계 모형화)
- [ ] Macro 변수 통합 (GDP, KOSPI 등)

---

## 📖 주요 참고문헌

1. Cox, D. R. (1972). Regression models and life-tables. *JRSS-B*, 34(2), 187-202.
2. Ishwaran, H., et al. (2008). Random survival forests. *Annals of Applied Statistics*, 2(3), 841-860.
3. Katzman, J. L., et al. (2018). DeepSurv: personalized treatment recommender system using a Cox proportional hazards deep neural network. *BMC Medical Research Methodology*, 18(1).
4. Lin, D. Y. (1994). Cox regression analysis of multivariate failure time data. *Statistics in Medicine*, 13(21), 2233-2247.
