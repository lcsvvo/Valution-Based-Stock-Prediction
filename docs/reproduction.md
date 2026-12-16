# 연구 재현

명령은 저장소 루트에서 실행합니다. 데이터 사용권이 있는 환경에서 원래의 상대경로와 파일명을 맞춥니다. 수집에 성공해도 교수 제공 데이터 또는 팀에서 판정한 보정 증빙과 같은 입력이 자동으로 만들어지지는 않습니다.

## 입력 계약

| 단계 | 필요한 입력 |
| --- | --- |
| 수집과 시점 정합 | FnGuide `data/raw/daily.parquet`, `data/raw/quarterly.parquet`, OpenDART 분기 공시·원문·접수 이력, KRX 거래일·가격·업종·상장구간, 기업행사와 배당 |
| 전처리와 최종 패널 | PIT 버전별 분기값, 동일 증권의 상장구간 키, 보통주·스팩·거래적격 상태, 과거 및 평가기간 일별 시장조정 데이터. `src/preprocessing/vqcm_final_panel.py`의 패리티 매니페스트와 입력 파일 목록을 사용 |
| STEP 41–44 | `data/processed/39_vqcm_panel/20261214_final/vqcm_panel.parquet`와 각 설정의 ROA·거래회전율·RIM 증빙 및 재무 감사 입력. STEP 42는 STEP 41 설정·결과를, STEP 43은 STEP 42 학습 설정을, STEP 44는 STEP 43 비교 결과를 사용 |
| STEP 45 | STEP 39 패널, STEP 41–44 설정·선행 결과, STEP 34 평가일별 패널, STEP 36 월별 패널 및 기존 시장·가격·기업행사 자료. 구체적인 경로와 해시 검사 목록은 `src/analysis/final_oos_backtest_data.py`의 `source_paths`, `read_config`, `verify_prior` 참고 |
| STEP 46–47, 할인 기업 후속 검증 | STEP 45 실행 매니페스트·원장 및 비교 결과, STEP 43 월별 비교, STEP 46 순위 비교, 할인 기업 검증 결과. 사후 분석 코드는 승인된 폴더에서 원본과 같은 상대경로의 자료를 읽음 |

월별 패널은 기준 신호일, 시장, 종목 식별자, 상장일 및 상장구간을 키로 사용합니다. 가격은 원종가와 수정수익률의 역할을 분리합니다. 재무는 기업·재무제표 범위·회계기간·공시 접수번호와 가용일이 맞아야 합니다. 단위, 컬럼명, 가용성 조건은 설정과 각 모듈의 검증에서 확인합니다. 소스가 특정 버전의 해시를 요구하면 동일한 승인본을 사용해야 합니다.

### 수집과 전처리

```sh
python -m src.quality.dart_fetch --help
python -m src.preprocessing.collect_filing_history --help
python -m src.preprocessing.collect_filing_financials --help
python -m src.preprocessing.final_preprocessing --help
python -m src.preprocessing.survivorship_recovery --help
python -m src.preprocessing.rim.run_rim_inputs --help
python -m src.analysis.run_m1_m4_quarterly --help
python -m src.preprocessing.vqcm_final_panel --help
```

사용하는 기능의 API 환경변수만 설정합니다. [환경변수 예시](../.env.example)에는 변수명만 나열했습니다. 배당 수집에는 `src.preprocessing.collect_corporate_actions`을 사용합니다. 국고채 수익률은 ECOS에서 확보해 RIM이 읽는 일별 경로 `data/processed/ecos/risk_free_rate_daily.csv`의 날짜와 금리 단위에 맞춥니다.

기업 수준의 공시 판정, 수기 대조 및 민감도 사례 증빙은 승인된 별도 JSON에 둡니다. 경로는 `VQ_AUDIT_EVIDENCE`로 지정합니다. 기본 경로는 `private/audit_evidence.json`입니다. 함수가 실제로 요구하는 키는 `read_evidence` 호출에서 확인할 수 있습니다. 예를 들어 `filing_collection_pilot`은 승인된 접수번호 목록과 확정 금액·기간, `historical_filing_pilot`은 값·가용일 대조 자료, `valuation_contribution_case_code`는 기존 사례 검증의 종목 식별자를 요구합니다. 별도 금액 정정 JSON·배당 증빙 역시 해당 모듈이 가리키는 위치에 승인된 원본을 둡니다. 증빙이 필요한 경로에서는 파일 없이 임의로 보정하거나 누락된 값을 채우지 않습니다.

### 모형 비교와 표본외 평가

```sh
python -m src.analysis.vqcm_feature_selection --help
python -m src.analysis.vqcm_baseline --help
python -m src.analysis.vqcm_ablation --help
python -m src.analysis.vqm_weight_optimization --help
python -m src.analysis.final_oos_backtest --no-figures
```

STEP 41과 STEP 42의 최종 패널 비교를 실행할 때는 각각 `--config config/41_vqcm_feature_selection_20261214_final.json`과 `--config config/42_vqcm_baseline_20261214_final.json`을 사용합니다.

STEP 45 기본 설정은 정정된 편도 0.15%입니다. STEP 45의 최초 실행 조건을 사용하려면 같은 명령에 `--config config/45_final_oos_backtest_original.json`을 지정합니다. 두 설정은 각각 원본 실행기가 검증하는 정정 해시와 사전 봉인 해시를 보존합니다. `--input-root`에는 위 상대경로 및 선행 설정 파일을 갖춘 입력 작업 디렉터리를, `--output-root`에는 검토 및 저장 권한이 있는 디렉터리를 지정할 수 있습니다. 후속 분석에서 기본 경로를 사용하려면 같은 평가 결과를 `outputs/`에 놓습니다. 실행 결과에는 실제 종목과 거래가 포함될 수 있습니다.

```sh
python -m src.analysis.vqm_recovery_validation
python -m src.analysis.vqm_investment_validation
python -m src.analysis.valuation_incremental_rank_ic
python -m src.analysis.valuation_contribution
```

사후 분석의 원본 기준 커밋은 코드에 출처로 남아 있습니다. 독립 저장소에서는 현재 포함된 STEP 45 분석 코드와 승인된 기존 실행 결과를 사용합니다. 사후 분석에 필요한 회사별 출력은 승인된 로컬 입력으로 준비합니다. 분석 코드는 현재 저장소에서 읽습니다. 별도 입력이 필요 없는 회귀 테스트는 저장소 루트에서 `python -m pytest -q`로 실행합니다.

## Streamlit

```sh
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

기본 실행은 입력 안내 화면을 표시합니다. 전체 기업 평가에는 `VALUE_QUEST_SNAPSHOT_DIR`에 지정한 승인된 로컬 스냅샷이 필요합니다. 배포 코드의 파일 계약은 다음과 같습니다.

| 파일 | 내용 |
| --- | --- |
| `manifest.json` | `evaluation_date`, `company_count`, 각 데이터 파일의 `files_sha256` |
| `companies.json.gz` | 고유 기업 ID와 이름·코드·시장, V·Q·C·M 부분 점수, 9개 지표, 주가 흐름, 선택적 뉴스 검색명(`news_name`) |
| `research.json` | 고정 전략의 `period`, `strategies`, `risk` |
| `cumulative_returns.json` | 일자 배열 `dates`와 길이가 같은 `vqm_equal`, `kospi` 누적수익률 배열 |

앱은 로드할 때 스냅샷 해시와 기업 수, 기업 ID 중복을 확인합니다. API는 선택 사항입니다. Gemini 질문 기능은 `GEMINI_API_KEY`와 선택적 `GEMINI_MODEL`을, 기업 뉴스 검색은 `NAVER_ID`와 `NAVER_SECRET`을 사용합니다. API 설정은 환경변수 또는 Streamlit Secrets로 전달합니다.

## 코드 기준

분석은 원본 통합 커밋 `133ced5a0`의 모듈과 설정을 기준으로 하고, 서비스는 배포 브랜치 `5ec721cbd`의 구현을 기준으로 합니다. 시점 검증, 모형 가중치 및 거래 계산을 보존하고 공개용 입력 경계만 변경했습니다. STEP 45 최초 실행과 후속 수수료 정정을 README에 함께 기록했습니다.
