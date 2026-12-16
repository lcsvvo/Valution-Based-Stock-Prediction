"""⑮ 거래정지 마무리 — v3 정지 구간 → 매매 제한 구간표(백테스트 입력)

입력
  --history  data/processed/halt/trading_suspension_history_v3.parquet (덮어쓰지 않음)
  --daily    data/raw/daily.parquet (거래일 달력·관측 확인용, Git 제외 원본)

산출 (--out, 기본 data/processed/halt)
  trading_restrictions.parquet  정지 구간 1행: 핵심 구간(core_*)·보수적 제한 구간(restrict_*)·효력일 근거·제한 사유
  halt_start_unknown.csv        시작 공시 미확인 구간(v3 '종료(시작 미확인)') 별도 상태 목록
  current_halt_fix.csv          현재 정지 중인데 v3 열린 구간이 없던 종목의 원인·수정 기록(F1·F2 규칙)

효력일 근거(effective_date_basis: start_basis / end_basis)
  OBSERVED          공시가 정지를 확인하고, daily 관측이 그 날짜를 확인(시작: 당일 거래량 0·전일 거래량>0, 종료: 마지막 정지일 거래량 0·다음날 거래량>0)
  OBSERVED_ZERO_RUN 기간이 본문에만 있는 공시(기간미상)에서 공시 후 20거래일 안 첫 거래량0 연속구간(관측)
  KRX_DELIST_LIST   KRX 상장폐지 목록의 정리매매 시작일·폐지일
  OPEN_CURRENT_LIST KIND 현재 매매거래정지 목록에 있고 종료 근거 없음(미종료)
  ESTIMATED         공시 시각 기반 추정(*_est). 경계 ±1거래일을 보수적으로 매매 금지
  UNKNOWN           시작 공시 미확인 등
거래량 0만으로 정지를 판정하지 않음. 정지 여부는 공시가 정하고, 거래량은 날짜 확인과 관측 종료(거래량>0)에만 사용.

F1  기간미상(본문) 공시의 관측 0거래량 구간이 daily 마지막 관측일까지 이어지고 현재 정지 목록에 있음 → 미종료로 연다
F3  현재 목록에 있으나 열린 구간 없음 + daily 끝까지 이어지는 0거래량 구간 시작 ±1거래일에 시작한 정지 공시 → 그 구간을 미종료로 연다
F2  현재 목록 일치로 열린 구간인데 시작 뒤 거래량>0 체결이 관측되고 그 뒤 다른 정지 공시가 있음 → 첫 체결일 전날 종료(관측)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


class Cal:
    def __init__(self, daily):
        d = daily[daily["종가(원)"].notna()]
        self.dates = np.array(sorted(d["거래일"].unique()), dtype="datetime64[ns]")
        self.last_obs = pd.Timestamp(self.dates[-1])
        self.V = d.pivot(index="거래일", columns="종목코드", values="거래량(주)").reindex(self.dates)

    def pos(self, t):
        return int(np.searchsorted(self.dates, np.datetime64(pd.Timestamp(t), "ns")))

    def shift(self, t, k):
        if pd.isna(t):
            return pd.NaT
        i = self.pos(t) + k
        if i < 0 or i >= len(self.dates):
            return pd.NaT
        return pd.Timestamp(self.dates[i])

    def vol(self, code, t):
        if pd.isna(t) or code not in self.V.columns:
            return np.nan
        i = self.pos(t)
        if i >= len(self.dates) or self.dates[i] != np.datetime64(pd.Timestamp(t), "ns"):
            return np.nan
        return self.V[code].iat[i]

    def last_valid(self, code):
        v = self.V[code].dropna() if code in self.V.columns else pd.Series(dtype=float)
        return pd.Timestamp(v.index[-1]) if len(v) else pd.NaT

    def first_pos_after(self, code, t):
        if code not in self.V.columns or pd.isna(t):
            return pd.NaT
        v = self.V[code].iloc[self.pos(t):]
        v = v[v > 0]
        return pd.Timestamp(v.index[0]) if len(v) else pd.NaT

    def zero_run_before(self, code, t):
        """t(포함) 이전으로 이어지는 거래량0 연속구간 시작일. 없으면 NaT"""
        if code not in self.V.columns:
            return pd.NaT
        i = self.pos(t)
        v = self.V[code].values
        j = i
        while j - 1 >= 0 and v[j - 1] == 0:
            j -= 1
        return pd.Timestamp(self.dates[j]) if j < i or (i < len(v) and v[i] == 0) else pd.NaT


def basis_start(cal, code, s):
    return "OBSERVED" if cal.vol(code, s) == 0 and cal.vol(code, cal.shift(s, -1)) > 0 else "ESTIMATED"


def basis_end(cal, code, e):
    return "OBSERVED" if cal.vol(code, e) == 0 and cal.vol(code, cal.shift(e, 1)) > 0 else "ESTIMATED"


def build(h, cal):
    rows, fixes = [], []
    h = h.sort_values(["stock_code", "halt_start_dt_est", "episode_id"])
    later_start = h.groupby("stock_code")["halt_start_dt_est"].transform("max")
    for e in h.itertuples(index=False):
        if isinstance(e.stock_code, str):
            code, src = e.stock_code, "daily"
        elif isinstance(e.delist_code, str) and not e.is_preferred:
            code, src = e.delist_code, "krx_delist_list"
        elif not e.is_preferred and isinstance(e.security_key, str) and e.security_key.isdigit() and len(e.security_key) == 5:
            code, src = e.security_key + "0", "isur+0(보통주 코드 규칙, daily 밖)"
        else:
            code, src = None, None
        r = dict(episode_id=e.episode_id, security_key=e.security_key, stock_code=code, code_source=src, corp=e.corp,
                 is_preferred=e.is_preferred, halt_kind=e.halt_kind, status_v3=e.status_v2, end_reason_v3=e.end_reason_v3,
                 core_start=pd.NaT, core_end=pd.NaT, start_basis="UNKNOWN", end_basis="UNKNOWN",
                 restriction_reason="", fix_rule="", start_unknown=e.status_v2 == "종료(시작 미확인)")
        if not isinstance(code, str):
            r["restriction_reason"] = "stock_code 미매칭(우선주·daily와 폐지목록 모두 없음) → is_tradable 적용 불가"
            rows.append(r)
            continue
        S = e.halt_start_dt_est
        if e.halt_kind == "combined_in_body":
            if pd.notna(e.obs_zero_run_start):
                S, E = e.obs_zero_run_start, e.obs_zero_run_end
                r.update(start_basis="OBSERVED_ZERO_RUN", end_basis="OBSERVED_ZERO_RUN",
                         restriction_reason="기간미상(본문) 공시 + 관측 0거래량 구간")
                if cal.last_valid(code) <= pd.Timestamp(E):  # 0거래량 구간이 종목의 daily 마지막 관측일까지 이어짐
                    if e.in_current_halt_list:
                        E = pd.NaT
                        r.update(end_basis="OPEN_CURRENT_LIST", fix_rule="F1",
                                 restriction_reason="기간미상(본문) 공시 후 daily 끝까지 0거래량 + 현재 정지 목록 → 미종료")
                    else:
                        r["restriction_reason"] += "(daily 끝까지 이어짐, 현재 목록에 없음)"
            elif pd.notna(S):
                E = S
                r.update(start_basis="ESTIMATED", end_basis="ESTIMATED",
                         restriction_reason="기간미상(본문), 관측 0거래량 구간 없음 → 추정 시작일±1거래일 금지")
            else:
                r["restriction_reason"] = "기간미상·달력 밖"
                rows.append(r)
                continue
        elif e.halt_kind in ("short", "one_day"):
            if pd.isna(S):
                r["restriction_reason"] = "달력 밖"
                rows.append(r)
                continue
            R = e.resume_dt_est
            E = cal.shift(R, -1) if pd.notna(R) and R > S else S
            r.update(start_basis=basis_start(cal, code, S), end_basis=basis_end(cal, code, E),
                     restriction_reason="장중 단기정지(당일 금지)" if e.halt_kind == "short" else "1일 정지")
        else:  # long, corp_action
            if pd.isna(S) and not r["start_unknown"] and pd.notna(e.start_notice_dt) and \
                    pd.Timestamp(e.start_notice_dt) >= cal.last_obs:
                r["restriction_reason"] = "정지 시작 공시가 daily 마지막 거래일 이후 → 달력 안 제한 없음(이후 데이터 확장 시 미종료 처리)"
                rows.append(r)
                continue
            if r["start_unknown"] or pd.isna(S):
                ref_end = e.resume_dt_est if pd.notna(e.resume_dt_est) else e.ref_start_dt
                if pd.isna(ref_end):
                    r["restriction_reason"] = "시작·종료 모두 달력 밖"
                    rows.append(r)
                    continue
                E = cal.shift(ref_end, -1)
                S = cal.zero_run_before(code, E) if pd.notna(E) else pd.NaT
                r.update(start_basis="UNKNOWN", end_basis=basis_end(cal, code, E) if pd.notna(E) else "UNKNOWN",
                         restriction_reason="시작 공시 미확인: 종료 직전 관측 0거래량 구간만 금지(시작 불명)")
                if pd.isna(E):
                    r["restriction_reason"] = "시작 미확인·종료가 daily 달력 밖(2014 이전 등) → 달력 안 제한 없음"
                    rows.append(r)
                    continue
                if pd.isna(S):
                    S = E
                    r["restriction_reason"] = "시작 공시 미확인: 관측 0거래량 구간 없음 → 종료 직전 1거래일만 금지"
            else:
                r["start_basis"] = basis_start(cal, code, S)
                if pd.notna(e.resume_dt_est):
                    E = cal.shift(e.resume_dt_est, -1)
                    r.update(end_basis=basis_end(cal, code, E), restriction_reason="정지~해제 공시")
                elif pd.notna(e.obs_end) and str(e.close_rule).startswith("R1"):
                    E = cal.shift(e.obs_end, -1)
                    r.update(end_basis="OBSERVED", restriction_reason="해제공시 미수집, daily 첫 체결일로 종료(관측)")
                elif "상장폐지" in str(e.status_v2):
                    if pd.notna(e.liq_start):
                        E = pd.Timestamp(e.liq_start) - pd.Timedelta(days=1)
                        r.update(end_basis="KRX_DELIST_LIST", restriction_reason="정지→정리매매(정리매매일은 delisting 모듈에서 처리)")
                    else:
                        E = e.delist_dt
                        r.update(end_basis="KRX_DELIST_LIST", restriction_reason="정지→상장폐지(정리매매 없음)")
                elif str(e.status_v2).startswith("미종료"):
                    E = pd.NaT
                    r.update(end_basis="OPEN_CURRENT_LIST", restriction_reason="미종료 정지")
                    fp = cal.first_pos_after(code, cal.shift(S, 1))
                    if pd.notna(fp) and e.in_current_halt_list and later_start.loc[
                            h.index[(h["episode_id"] == e.episode_id)][0]] > S:
                        E = cal.shift(fp, -1)
                        r.update(end_basis="OBSERVED", fix_rule="F2",
                                 restriction_reason="현재 목록 일치로 열린 구간이나 시작 뒤 체결 관측 + 이후 정지 공시 → 첫 체결일 전날 종료")
                else:
                    E = S
                    r.update(end_basis="UNKNOWN", restriction_reason=f"종료 근거 없음({e.status_v2}) → 시작일만 금지")
        r["core_start"], r["core_end"] = pd.Timestamp(S) if pd.notna(S) else pd.NaT, pd.Timestamp(E) if pd.notna(E) else pd.NaT
        rows.append(r)
    out = pd.DataFrame(rows)
    # F3 현재 목록에 있으나 열린 구간이 없음 → daily 끝까지 이어지는 0거래량 구간 시작일 ±1거래일에 시작한 정지 공시가 있으면 그 구간을 연다
    cur_codes = set(h[h["in_current_halt_list"] & h["stock_code"].notna()]["stock_code"])
    open_codes = set(out[out["core_start"].notna() & out["core_end"].isna()]["stock_code"])
    for c in sorted(cur_codes - open_codes):
        lv = cal.last_valid(c)
        zs = cal.zero_run_before(c, lv) if pd.notna(lv) else pd.NaT
        if pd.isna(zs):
            continue
        m = (out["stock_code"] == c) & out["core_start"].between(cal.shift(zs, -1), cal.shift(zs, 1))
        if not m.any():
            continue
        i = out[m].index[-1]
        out.loc[i, ["core_start", "core_end"]] = [zs, pd.NaT]
        out.loc[i, ["start_basis", "end_basis", "fix_rule"]] = ["OBSERVED_ZERO_RUN", "OPEN_CURRENT_LIST", "F3"]
        out.loc[i, "restriction_reason"] = ("정지 공시(규칙상 단기 종료) 시작일과 daily 끝까지 이어지는 0거래량 구간 시작이 일치 + "
                                            "현재 정지 목록 → 미종료. 실제 장기정지 사유 공시 미수집 추정")
    # 보수적 제한 구간: 추정 경계 ±1거래일
    out["restrict_start"] = [cal.shift(s, -1) if b == "ESTIMATED" and pd.notna(cal.shift(s, -1)) else s
                             for s, b in zip(out["core_start"], out["start_basis"])]
    out["restrict_end"] = [cal.shift(t, 1) if b == "ESTIMATED" and pd.notna(cal.shift(t, 1)) else t
                           for t, b in zip(out["core_end"], out["end_basis"])]
    out["is_open"] = out["core_start"].notna() & out["core_end"].isna()
    out["effective_date_basis"] = out["start_basis"] + "/" + out["end_basis"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--history", default="data/processed/halt/trading_suspension_history_v3.parquet")
    ap.add_argument("--daily", default="data/raw/daily.parquet")
    ap.add_argument("--out", default="data/processed/halt")
    a = ap.parse_args()
    h = pd.read_parquet(a.history)
    d = pd.read_parquet(a.daily, columns=["거래일", "종목코드", "종가(원)", "거래량(주)"])
    d["거래일"] = pd.to_datetime(d["거래일"])
    cal = Cal(d)
    out = build(h, cal)
    o = Path(a.out)
    out.to_parquet(o / "trading_restrictions.parquet", index=False)
    su = h[h["status_v2"] == "종료(시작 미확인)"][["episode_id", "security_key", "stock_code", "corp", "halt_kind",
                                                 "end_notice_dt", "end_title", "resume_dt_est", "flags"]]
    su = su.merge(out[["episode_id", "core_start", "core_end", "start_basis", "restriction_reason"]], on="episode_id")
    su["state"] = "START_UNKNOWN"
    su.to_csv(o / "halt_start_unknown.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    # 현재 목록인데 v3 열린 구간 없던 종목 → 수정 기록
    cur = h[h["in_current_halt_list"] & h["stock_code"].notna()]
    open_v3 = set(cur[cur["status"].str.startswith("미종료(현재 정지")]["stock_code"])
    fx = out[out["fix_rule"] != ""].copy()
    fx["had_open_episode_v3"] = fx["stock_code"].isin(open_v3)
    fx = fx.merge(h[["episode_id", "start_notice_dt", "start_title", "current_list_reason"]], on="episode_id", how="left")
    # 수정 후에도 열린 구간이 없는 현재 목록 종목 → 사유 기록(수정 안 함)
    still = sorted(set(cur["stock_code"]) - set(out[out["is_open"]]["stock_code"]))
    extra = []
    for c in still:
        lv, lp = cal.last_valid(c), cal.first_pos_after(c, cal.shift(cal.last_obs, -5))
        last_ep = h[h["stock_code"] == c].sort_values("start_notice_dt").iloc[-1]
        if pd.isna(last_ep["halt_start_dt_est"]) and pd.notna(last_ep["start_notice_dt"]) and \
                pd.Timestamp(last_ep["start_notice_dt"]) >= cal.last_obs:
            extra.append(dict(stock_code=c, corp=last_ep["corp"], fix_rule="NONE",
                              current_list_reason=last_ep["current_list_reason"],
                              restriction_reason=f"수정 불필요: 정지 시작 공시 {last_ep['start_notice_dt']:%Y-%m-%d} 가 daily 마지막 거래일 이후"))
            continue
        extra.append(dict(stock_code=c, corp=last_ep["corp"], fix_rule="NONE",
                          current_list_reason=last_ep["current_list_reason"],
                          restriction_reason=(f"수정 안 함: 마지막 공시 {last_ep['start_title']}({last_ep['status_v2']}). "
                                              f"daily 마지막 관측 {lv:%Y-%m-%d}, 최근 5거래일 체결 "
                                              f"{'있음' if pd.notna(lp) else '없음'}. 0거래량 구간 시작 ±1거래일에 시작한 정지 공시 없음 "
                                              "→ 해제 추정일 오류 또는 재정지 공시 미수집 가능. 시작일 근거 없음(KIND 재조회 필요)")))
    fx = pd.concat([fx, pd.DataFrame(extra)], ignore_index=True)
    fx.to_csv(o / "current_halt_fix.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    print(out["effective_date_basis"].value_counts().to_string())
    print("open:", int(out["is_open"].sum()), "fixes:", fx["fix_rule"].value_counts().to_dict(), "start_unknown:", len(su))
    print(fx[["stock_code", "corp", "fix_rule", "core_start", "core_end", "had_open_episode_v3"]].to_string())


if __name__ == "__main__":
    main()
