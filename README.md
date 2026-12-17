# Valution Based Stock Prediction

## Overview

- 한국 상장주식의 상대가치평가와 향후 60거래일 시장조정수익률 순위를 분석한 팀 연구
- 실적이 비슷한 기업을 비교하는 방식과 단순 업종 비교의 예측력 검증
- 업종 대비 할인 기업을 선별한 뒤 기업의 질과 시장 반응을 더했을 때 순위와 모의투자 성과가 개선되는지 평가

**[VALUE QUEST Streamlit 앱 열기](https://value-quest.streamlit.app/)**

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/dashboard-ranking.png" alt="VALUE QUEST 가중치 설정과 기업 평가 화면" width="430"><br>
      가중치 설정과 기업 평가
    </td>
    <td align="center" width="50%">
      <img src="docs/images/dashboard-performance.png" alt="VALUE QUEST 전략 성과와 시장 현황 화면" width="430"><br>
      전략 성과와 시장 현황
    </td>
  </tr>
</table>

기업명을 가린 실제 서비스 화면

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white) ![DuckDB](https://img.shields.io/badge/DuckDB-333333?style=flat&logo=duckdb&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

## Data

| 항목 | 범위 |
| --- | --- |
| 대상 | KOSPI, KOSDAQ 보통주 |
| 관측 단위 | 종목별 일별 가격, 기업별 분기 재무, 종목별 월말 신호 |
| 시간 분할 | 학습 2014–2021년, 내부 검증 2022–2023년, 독립 평가 2024–2026년 |
| 평가 마감 | 월말 신호 2026년 10월, 60거래일 수익률 확인 신호 2026년 7월, 모의투자 장부 2026년 11월 25일 |

| 출처 | 사용 범위와 접근 |
| --- | --- |
| [FnGuide DataGuide](https://www.dataguide.co.kr/) | 교수 제공 가격과 재무 자료, 사용권이 있는 환경에서 별도 확보 |
| [OpenDART](https://opendart.fss.or.kr/) | 공시 접수일, 재무제표, 정정공시, API 키로 접근 |
| [KRX 정보데이터시스템](https://data.krx.co.kr/), [KIND](https://kind.krx.co.kr/) | PBR, 가격, 시장지수, 업종, 상장 이력, 기업행사, 출처별 이용조건 적용 |
| [한국은행 ECOS](https://ecos.bok.or.kr/) | 잔여이익모형(RIM) 비교용 국고채 10년물 수익률 |

- 자료별 이용조건과 재배포 권리를 고려해 원본 데이터 파일, 종목별 예측 및 거래 데이터 파일, 학습 객체, 앱 스냅샷 비공개

## Research Design

1. **공시 가용일 기준으로 월별 패널 구축**

   - PIT(point-in-time) 기준에 따라 결산일과 가용일을 분리하고, 정정공시는 해당 버전의 가용일부터 반영
   - 연결과 별도 재무의 범위와 회계기간, 단위를 확인해 누적 재무를 분기 단독값으로 환산
   - 시장, ISIN, 상장일, 상장구간으로 종목을 연결하고 거래정지와 상장폐지 반영

2. **피어 선정 방식과 가치 신호 비교**

   - M1은 `1 − 기업의 KRX PBR / 시장, 월, 업종이 같은 적격 피어 PBR 중앙값`으로 계산
   - 재무 유사성(M2), 분기 영업이익 동조성(M3), 두 기준의 결합(M4)과 M1 비교

3. **VQCM 후보 검증과 변수 균등 VQM 구성**

   - 가치(V)는 저PBR과 M1, 기업의 질(Q)은 매출 증가율과 분기 영업이익률, 시장 반응(M)은 저회전율, 역방향 60거래일 모멘텀, 저변동성 사용
   - 단일 신호, Elastic Net, LightGBM, 현금흐름(C) 제거, 무성장 RIM 추가, 정보군별 가중치를 공통 표본에서 비교
   - 변수 균등 VQM은 일곱 변수의 방향을 맞춘 뒤 시장과 월별 백분위 순위를 각각 1/7씩 결합

4. **독립기간 순위 예측과 1억 원 모의투자 평가**

   - 저PBR, 저변동성, 변수 균등 VQM, 가중 VQM, 저변동성 집단 내 VM을 평가 전에 고정. 사전 지정 주 순위 기준은 저변동성
   - 월말 신호일 이후 60거래일 시장조정수익률로 평가하고, 해당 기간을 넘는 진입, 종료, 정산 라벨 제외
   - 다음 거래일의 검증된 원종가에서 정수 주식 거래. 거래비용, 배당, 미체결, 상장폐지 정산을 원장에 반영

## Analysis Workflow

```mermaid
flowchart LR
    accTitle: 기업가치평가 연구 흐름
    accDescr: 월말 패널에서 피어와 모형을 비교하고, 전략을 고정해 독립기간의 순위와 모의투자 성과를 평가.

    A["PIT 월말 패널<br/>재무, 주가, 업종"]
    B["피어 비교<br/>저PBR, M1–M4"]
    C["VQCM 모형 비교<br/>Elastic Net, LightGBM"]
    D["전략 5개 고정<br/>균등 VQM, 가중 VQM 포함"]
    E["60거래일 Rank IC<br/>1억 원 모의투자"]

    A -->|"2014–2021 학습"| B
    B --> C
    C -->|"2022–2023 검증"| D
    D -->|"2024–2026 독립 평가"| E
```

## Key Results

### Peer Selection

- 공시 이력 복구 후 16분기와 20분기 사양을 검토했으나 실적 동조성 피어가 단순 업종 비교보다 우수하다는 근거 미확보
- 내부 검증 공통 S9의 Rank IC는 저변동성 0.1769, 변수 균등 VQM 0.1745, Elastic Net 0.1288, LightGBM 0.1388

### Out-of-Sample Ranking

- Rank IC는 월말 점수 순위와 이후 60거래일 시장조정수익률 순위의 월별 Spearman 상관 평균
- 변수 균등 VQM의 독립 평가 Rank IC **0.1251**, 유효 31개월
- [독립 평가 모형별·시장별 집계표](outputs/investment_results/final_oos_backtest/tables/oos_prediction_performance.csv)
- 동일 기간 사후 비교의 95% 구간은 3개월 블록 부트스트랩, p값은 Holm 보정 적용

| 비교 | 결과 | 해석 |
| --- | --- | --- |
| 전체 S9, VQM − QM | ΔIC −0.0058, 95% 구간 [−0.0227, +0.0105], Holm p=1.00 | 가치 두 변수의 추가 예측력 미확인 |
| 할인 기업 공통 후보군, VQM − V | ΔIC +0.0814, 95% 구간 [+0.0451, +0.1151], Holm p=0.00084 | 할인 기업 내 Q와 M을 더했을 때 순위 예측력 개선 |
| 전체 S9의 선정 종목 | 업종 대비 할인 비율 QM 59.81%, VQM 99.94% | 가치 변수가 할인 기업 선별에 기여 |

### Backtest

| 2024년 2월–2026년 11월 | 편도 비용 | 순누적수익률 | Sharpe | 최대낙폭 |
| --- | ---: | ---: | ---: | ---: |
| VQM, 최초 비용 가정 | 0.25% | +67.76% | 1.05 | −16.97% |
| VQM, 비용 정정 후 | 0.15% | +73.57% | 1.12 | −16.8% |
| KOSPI 가격지수 | 해당 없음 | +84.76% | 0.78 | −48.5% |

- 두 비용 조건에서 VQM은 고정 전략 5개 중 누적수익률 1위, KOSPI 가격지수 수익률에는 미달
- [편도 0.15% 기준 전략 5개 백테스트 집계표](outputs/investment_results/final_oos_backtest/tables/final_portfolio_performance.csv)
- 편도 0.15%의 전체 S9 사후 비교에서 VQM − QM 월 순수익률은 +0.90%p, 95% 구간 [−0.48, +3.02]%p, Holm p=0.88

<p align="center">
  <img src="docs/images/backtest-nav.png" alt="전략 5개와 KOSPI 가격지수의 일별 순자산 추이 비교" width="680">
  <br><sub>2024년 2월–2026년 11월, 초기자금 1억 원, 편도 거래비용 0.15%. 점선은 KOSPI 가격지수를 초기자금에 맞춰 환산한 비교 기준.</sub>
</p>

## Limitations

- 공통 표본 S9는 최종 VQM에 쓰지 않는 현금흐름 변수까지 완전관측을 요구하므로 결과의 일반화에 제약
- 60거래일 라벨의 인접 월 중첩과 독립 평가 유효 31개월로 통계 해석에 제약
- 배당을 반영한 포트폴리오와 배당을 제외한 가격지수의 비교 기준 차이
- 편도 0.15% 기준으로 순손익 상위 한 종목이 VQM 손익의 36.8%를 차지했으며 일부 거래정지와 상장폐지 정산에는 확인 한계 존재
- 할인 축소는 피어 배수와 장부가치 변화에도 영향받으므로 사업 가치 개선의 직접 근거로 해석하기 어려움

## Repository Structure

```text
.
├── src/       수집, PIT 전처리, 가치평가, 모형, 백테스트
├── config/    모형 비교와 독립 평가 설정
├── app/       기업 평가와 고정 전략 비교 Streamlit 앱
├── tests/     가상 입력 기반 핵심 검증
├── outputs/   독립 평가와 백테스트 집계표
└── docs/      입력 조건과 실행 방법
```

- 분석과 앱 실행 방법과 승인된 데이터 배치 조건은 [재현 안내](docs/reproduction.md) 참고
