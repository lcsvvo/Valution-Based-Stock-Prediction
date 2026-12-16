"""Replay reviewed STEP 10 amount corrections on dated STEP 39 inputs."""

from pathlib import Path

import numpy as np
import pandas as pd

from .filing_amount_units import FACT_KEY, load_reviewed_amounts
from .financial_timing import within
from .metric_gap_recovery.roe_calc import CellIndex, Ttm, equity, month_end, resolve_cells
from .metric_gap_recovery.roe_cells import KINDS


CUTOFF = pd.Timestamp("2024-01-01")
REVIEWS = tuple(Path("outputs/10_filing_financials/tables") / f"amount_unit_{name}.csv"
                for name in ("review", "recovery", "final_review"))
FLOW_KINDS = {"revenue": "sales", "operating_income": "op"}


def matches(before, after):
    return np.isclose(np.asarray(before, dtype=float), np.asarray(after, dtype=float), rtol=1e-9, atol=1e-8)


class FinancialReplay:
    def __init__(self, path):
        reviewed = {}
        for review in REVIEWS:
            reviewed.update(load_reviewed_amounts(review))
        self.issuers = {key[1] for key in reviewed}
        fields = [*FACT_KEY, "available_date", "report_period_end", "fiscal_start", "amount"]
        facts = pd.read_parquet(path, columns=fields, filters=[("corp_code", "in", sorted(self.issuers))])
        keys = list(FACT_KEY)
        facts[keys] = facts[keys].fillna("")
        evidence = pd.DataFrame(reviewed.values())[keys + ["xbrl_amount", "original_amount"]]
        facts = facts.merge(evidence, on=keys, how="left", validate="one_to_one")
        changed = facts.original_amount.notna()
        if changed.sum() != len(reviewed) or not facts.loc[changed, "amount"].eq(facts.loc[changed, "original_amount"]).all():
            raise ValueError("STEP 10 v3 does not contain the reviewed correction amounts")
        self.receipts = facts[["corp_code", "rcept_no", "report_period_end", "fiscal_start"]].drop_duplicates()
        self.receipts["fye"] = pd.to_datetime(self.receipts.fiscal_start).dt.month.sub(2).mod(12).add(1)
        self.receipts = self.receipts[["corp_code", "rcept_no", "fye"]].drop_duplicates()
        self.receipts = self.receipts.drop_duplicates(["corp_code", "rcept_no"], keep=False)
        self.count = int(changed.sum())
        self.indexes = {}
        facts = facts.rename(columns={"fs_div": "scope", "available_date": "known_on"})
        facts["kind"] = facts.metric.map({key: kind for key, (_, kind) in KINDS.items()} | FLOW_KINDS)
        permitted = facts.metric.map({key: scope for key, (scope, _) in KINDS.items()})
        facts = facts.loc[facts.currency.eq("KRW") & facts.kind.notna()
                          & (permitted.isna() | permitted.eq(facts.scope))].copy()
        for name in ("start", "end", "known_on"):
            facts[name] = pd.to_datetime(facts[name]).astype("datetime64[ns]")
        facts["source"] = "step10_facts"
        self.cells = []
        for values in (facts.xbrl_amount.fillna(facts.amount), facts.amount):
            raw = facts.assign(amount=pd.to_numeric(values, errors="coerce")).dropna(subset=["amount", "end", "known_on"])
            income = resolve_cells(raw.loc[~raw.kind.isin(FLOW_KINDS.values())])
            flows = raw.loc[raw.kind.isin(FLOW_KINDS.values())].assign(derived=False)
            cell_key = ["corp_code", "scope", "kind", "start", "end", "known_on"]
            flows = flows.drop_duplicates([*cell_key, "amount"]).drop_duplicates(cell_key, keep=False)
            self.cells.append(pd.concat([income, flows], ignore_index=True))

    def index(self, variant, version, flow=None):
        key = (variant, version, flow)
        if key not in self.indexes:
            cells = self.cells[variant]
            if flow is not None:
                cells = cells.loc[cells.kind.eq(flow)].assign(kind="ni")
            self.indexes[key] = CellIndex(cells, version=version)
        return self.indexes[key]

    def evaluate(self, anchors, fields, version="latest"):
        anchors = anchors.merge(self.receipts, on=["corp_code", "rcept_no"], how="left", validate="many_to_one")
        anchors = anchors.dropna(subset=["scope", "period", "asof", "fye"])
        if anchors.empty:
            return (pd.DataFrame(columns=fields, dtype=float),) * 2
        anchors["fye"] = anchors.fye.astype(int)
        results = []
        for variant in range(len(self.cells)):
            corp, scope, period, fye, asof = (anchors[name] for name in ("corp_code", "scope", "period", "fye", "asof"))
            output = {}
            if set(fields) & {"roe", "net_income_ttm", "equity", "opening_equity", "debt_equity_base"}:
                source = self.index(variant, version)
                closing = equity(source, corp, scope, period, asof)[0]
                opening = equity(source, corp, scope, month_end(period, -12), asof)[0]
                output.update(equity=closing, opening_equity=opening, debt_equity_base=np.where(scope.eq("OFS"), closing, np.nan))
                if set(fields) & {"roe", "net_income_ttm"}:
                    ni = Ttm(source, corp, scope, period, fye, asof).compute()[0]
                    output.update(net_income_ttm=ni, roe=np.divide(ni, np.where((closing > 0) & (opening > 0),
                                                                             (opening + closing) / 2, np.nan)))
            for kind, column in (("sales", "revenue"), ("op", "operating_income")):
                if not any(name.startswith(column) for name in fields) and "operating_margin" not in fields:
                    continue
                # Ttm's access and fiscal-quarter rules apply identically to each flow.
                flow = self.index(variant, version, kind)
                ttm = Ttm(flow, corp, scope, period, fye, asof)
                output[f"{column}_q"] = ttm.quarter(period, ttm.m)
                if f"{column}_ttm" in fields:
                    output[f"{column}_ttm"] = ttm.compute()[0]
                if "revenue_yoy" in fields and kind == "sales":
                    prior = ttm.quarter(month_end(period, -12), ttm.m)
                    output["revenue_yoy"] = output["revenue_q"] / np.where(prior > 0, prior, np.nan) - 1
            if "operating_margin" in fields:
                sales = output["revenue_q"]
                output["operating_margin"] = output["operating_income_q"] / np.where(sales > 0, sales, np.nan)
            results.append(pd.DataFrame(output, index=anchors.row).reindex(columns=fields))
        return results


def monthly_anchors(panel, name, keep):
    fields = {"corp_code": "corp_code", "receipt": "rcept_no", "scope": "scope",
              "period_end": "period", "available_on": "asof"}
    valid = keep & panel[f"{name}_corp_code"].notna() & panel[f"{name}_available_on"].le(panel.dt)
    valid &= within(panel.dt, panel[f"{name}_period_end"], 6)
    return panel.loc[valid, [f"{name}_{field}" for field in fields]].rename(
        columns={f"{name}_{field}": target for field, target in fields.items()}).assign(row=lambda x: x.index)


def apply_monthly(panel, replay, keep, history, record):
    liabilities = history.loc[history.verified_liabilities.notna(),
                              ["corp_code", "scope", "rcept_no", "period_end", "verified_liabilities"]]
    liabilities = liabilities.drop_duplicates().drop_duplicates(
        ["corp_code", "scope", "rcept_no", "period_end"], keep=False).rename(columns={"period_end": "period"})
    for name, field in (("q_roe", "roe"), ("q_rev_yoy", "revenue_yoy"), ("q_opm_q", "operating_margin"),
                        ("v_ep_6m", "net_income_ttm"), ("q_debt_eq", "debt_equity_base")):
        anchors = monthly_anchors(panel, name, keep)
        if name == "q_debt_eq":
            anchors = anchors.merge(liabilities, on=["corp_code", "scope", "rcept_no", "period"],
                                    validate="many_to_one")
        for version in ("latest", "first"):
            before, after = replay.evaluate(anchors, [field], version)
            active = before.index
            old, new = before[field], after[field]
            if name == "v_ep_6m":
                cap = panel.loc[active, "ctl_mcap"].where(lambda s: s.gt(0))
                old, new = old / cap, new / cap
            if name == "q_debt_eq":
                debt = anchors.set_index("row").verified_liabilities.reindex(active)
                old, new = debt / old.where(old.gt(0)), debt / new.where(new.gt(0))
            stored = panel.loc[active, name]
            update = matches(stored, old) & ~matches(stored, new) & old.notna() & new.notna()
            active = active[update]
            if len(active):
                record(panel, active, name, new.loc[active], f"STEP10.v3.{version}")

    # STEP 30 TTM margin stores both original input amounts. Reuse its verified
    # period with the same issuer and scope as the available quarterly margin.
    anchors = monthly_anchors(panel, "q_opm_q", keep)
    anchors = anchors.loc[panel.loc[anchors.row, "q_opm_ttm_period_end"].to_numpy() == anchors.period.to_numpy()]
    anchors["asof"] = panel.loc[anchors.row, "q_opm_ttm_available_on"].to_numpy()
    anchors = anchors.loc[anchors["asof"].le(panel.loc[anchors.row, "dt"].to_numpy())]
    fields = ["revenue_ttm", "operating_income_ttm"]
    before, after = replay.evaluate(anchors, fields)
    active = before.index
    for field in fields:
        name = f"q_opm_ttm_{field}"
        stored = panel.loc[active, name]
        hit = matches(stored, before[field]) & ~matches(stored, after[field]) & after[field].notna()
        record(panel, active[hit], name, after.loc[active[hit], field], "STEP10.v3.latest")
    sales = panel.loc[active, "q_opm_ttm_revenue_ttm"]
    margin = panel.loc[active, "q_opm_ttm_operating_income_ttm"] / sales.where(sales.gt(0))
    old = before.operating_income_ttm / before.revenue_ttm.where(before.revenue_ttm.gt(0))
    stored = panel.loc[active, "q_opm_ttm"]
    hit = matches(stored, old) & ~matches(stored, margin)
    record(panel, active[hit], "q_opm_ttm", margin.loc[active[hit]], "STEP10.v3.latest")


def update_history(history, replay):
    fields = ["revenue_q", "operating_income_q", "net_income_q", "equity"]
    use = history.corp_code.isin(replay.issuers) & history.available_on.lt(CUTOFF)
    part = history.loc[use]
    anchors = part[["corp_code", "rcept_no", "scope"]].assign(
        row=part.index, period=part.period_end, asof=part[["available_on", "max_input_available_date"]].max(axis=1))
    counts = dict.fromkeys(fields, 0)
    for policy in ("latest", "first"):
        before, after = replay.evaluate(anchors, fields, policy)
        for name in fields:
            current = history.loc[before.index, name]
            new = after[name]
            update = matches(current, before[name]) & ~matches(current, new) & new.notna()
            counts[name] += int(update.sum())
            history.loc[new.index[update], name] = new[update]
    return counts
