"""Period- and receipt-aware accounting rules for the STEP 24 supplement."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal, InvalidOperation

import pandas as pd

from .filing_facts import ASSETS, LIABILITIES, OF_EQUITY, OPERATING, QUARTER, REVENUE, TOTAL_EQUITY
from .filing_repair_rules import as_date, calendar_start, is_month_end
from .ofs_periods import move_quarters

DAY = timedelta(days=1)
ANCHOR = ["corp_code","receipt","period_end","scope","receipt_date","financial_available_on"]
NEEDS = ("previous_q_revenue","revenue_yoy","debt_to_equity","operating_margin")
SOURCE_RANK = {"parquet":0,"sqlite":1,"api_cache":2,"zip":3}


@dataclass(frozen=True)
class Meta:
    corp: str
    receipt: str
    received: object
    available: object
    period: object
    code: str

    @property
    def quarter(self):
        return QUARTER.get(self.code)


@dataclass(frozen=True)
class Evidence:
    receipt: str
    scope: str
    metric: str
    start: object
    end: object
    currency: str
    amount: Decimal
    precision: Decimal
    origin: str
    artifact: str
    reference: str
    account_id: str = ""
    account_name: str = ""
    source_unit: str = ""
    statement: str = ""


@dataclass(frozen=True)
class Recovered:
    amount: Decimal
    inputs: tuple
    method: str


def ledger(receipts, versions):
    """Record known versions even if they have no usable facts."""
    objects = defaultdict(set)
    filing_dates = receipts.rename(columns={"receipt_date":"received","available_date":"available",
        "report_period_end":"end","report_code":"report"})[["corp_code","rcept_no","received","available","end","report"]]
    history_dates = versions.rename(columns={"receipt_date":"received","available_on":"available",
        "ordering_end":"end","report_code":"report"})[filing_dates.columns]
    for row in pd.concat([filing_dates,history_dates],ignore_index=True).drop_duplicates().itertuples(index=False):
        dates = (as_date(row.received),as_date(row.available),as_date(row.end))
        if pd.isna(row.rcept_no) or not str(row.rcept_no).isdigit() or len(str(row.rcept_no))!=14:
            continue
        if pd.notna(row.corp_code) and row.report in QUARTER and all(dates) and dates[2]<dates[0]<dates[1] and dates[1].year<2024:
            objects[str(row.rcept_no)].add(Meta(str(row.corp_code),str(row.rcept_no),*dates,row.report))
    accepted, conflicts = {},set()
    by_period = defaultdict(list)
    for number,options in objects.items():
        if len({(z.corp,z.received,z.period,z.code) for z in options})!=1:
            conflicts.add(number)
            continue
        latest = max(options,key=lambda z:z.available)
        by_period[(latest.corp,latest.period)].append(latest)
        accepted[number] = latest
    return accepted,by_period,conflicts


def previous_receipt(anchor, prior_end, expected_quarter, by_period):
    known = [item for item in by_period.get((anchor.corp,prior_end),()) if item.available<=anchor.available]
    if not known:
        return None
    cut = max(x.available for x in known)
    latest = [x for x in known if x.available==cut]
    return latest[0] if len(latest)==1 and latest[0].quarter==expected_quarter else None


def dependencies(anchor, by_period):
    if not anchor or not is_month_end(anchor.period) or anchor.quarter is None:
        return None,None,None
    previous_year = previous_receipt(anchor,move_quarters(anchor.period,-4),anchor.quarter,by_period)
    if anchor.quarter==1:
        return previous_year,None,None
    previous_quarter = previous_receipt(anchor,move_quarters(anchor.period,-1),anchor.quarter-1,by_period)
    previous_year_quarter = previous_receipt(
        anchor,move_quarters(anchor.period,-5),anchor.quarter-1,by_period) if previous_year else None
    return previous_year,previous_quarter,previous_year_quarter


def decimal(value):
    if value is None or pd.isna(value):
        return None
    try:
        v = Decimal(str(value).replace(",","").strip())
    except (ValueError, InvalidOperation):
        return None
    return v if v.is_finite() else None


class Facts:
    def __init__(self):
        self.values = defaultdict(list)
        self.scopes = defaultdict(set)
        self.currency = defaultdict(set)
        self.periods = defaultdict(set)

    def add(self, e):
        self.scopes[(e.receipt,e.metric)].add(e.scope)
        self.currency[(e.receipt,e.scope,e.metric)].add(e.currency)
        self.periods[(e.receipt,e.scope,e.metric)].add((e.start,e.end))
        if e.currency=="KRW":
            self.values[(e.receipt,e.scope,e.metric,e.start,e.end)].append(e)

    def get(self, receipt, scope, metric, start, end):
        if receipt is None:
            return None,"receipt_or_version_missing"
        key = (receipt.receipt,scope,metric,start,end)
        options = self.values.get(key,())
        if not options:
            scopes = self.scopes.get((receipt.receipt,metric),())
            currencies = self.currency.get(key[:3],())
            return None, ("scope_mismatch" if scopes and scope not in scopes else
                          "currency_or_unit_unverified" if currencies and "KRW" not in currencies else
                          "period_or_duration_mismatch" if currencies else "account_not_found")
        ordered = sorted(options,key=lambda e:(SOURCE_RANK[e.origin],e.precision,e.artifact,e.reference))
        selected = ordered[0]
        # Known differences within source reporting precision do not change the selected value.
        if any(abs(e.amount-selected.amount)>(selected.precision+e.precision)/2 for e in ordered[1:]):
            return None,"source_value_conflict"
        return Recovered(selected.amount,(("add",selected),),"reported"),""


def close_value(recovered, prior):
    if not recovered or prior is None or pd.isna(prior):
        return True
    allowance = sum(e.precision for _,e in recovered.inputs)/2
    return abs(recovered.amount-Decimal(str(prior)))<=max(allowance,Decimal("0.01"))


def standalone(facts, anchor, earlier, scope, metric):
    if anchor is None or not is_month_end(anchor.period):
        return None,"report_period_unverified"
    start = calendar_start(anchor.period,3)
    direct, reason = facts.get(anchor,scope,metric,start,anchor.period)
    if direct or anchor.quarter==1 or reason=="source_value_conflict":
        return direct,reason
    year_start = calendar_start(anchor.period,anchor.quarter*3)
    accumulated, why = facts.get(anchor,scope,metric,year_start,anchor.period)
    if not accumulated:
        return None,why
    if (earlier is None or earlier.quarter!=anchor.quarter-1 or earlier.period!=start-DAY
            or earlier.available>anchor.available):
        return None,"prior_ytd_receipt_missing_or_late"
    prior, why = facts.get(earlier,scope,metric,year_start,start-DAY)
    if not prior:
        return None,why
    return Recovered(accumulated.amount-prior.amount,accumulated.inputs+(("subtract",prior.inputs[0][1]),),
                     "verified_ytd_difference"),""


def compare_revenue(facts, anchor, by_period, scope, frozen_current):
    earlier_year, earlier_quarter, earlier_year_quarter = dependencies(anchor,by_period)
    current, current_reason = standalone(facts,anchor,earlier_quarter,scope,REVENUE)
    if current and not close_value(current,frozen_current):
        current,current_reason = None,"conflict_with_validated_current_revenue"
    if not is_month_end(anchor.period):
        return current,None,None,current_reason,"report_period_unverified"
    base_end = move_quarters(anchor.period,-4)
    base_start = calendar_start(base_end,3)
    previous, why = facts.get(anchor,scope,REVENUE,base_start,base_end)
    if previous is None and why!="source_value_conflict":
        previous, why = standalone(facts,earlier_year,earlier_year_quarter,scope,REVENUE)
    if not (current and previous):
        return current,previous,None,current_reason,why or current_reason
    if previous.amount<=0:
        return current,previous,None,current_reason,"nonpositive_yoy_denominator"
    result = Recovered(current.amount/previous.amount-1,
        current.inputs+tuple(("base_"+side,e) for side,e in previous.inputs),"ordinary_quarter_yoy")
    return current,previous,result,current_reason,""


def balance(facts, anchor, scope, baseline):
    assets, ar = facts.get(anchor,scope,ASSETS,None,anchor.period)
    debt, dr = facts.get(anchor,scope,LIABILITIES,None,anchor.period)
    equity_metric = TOTAL_EQUITY if scope=="CFS" else OF_EQUITY
    total, er = facts.get(anchor,scope,equity_metric,None,anchor.period)
    values = {"assets":assets,"liabilities":debt,"total_equity":total}
    reasons = {"assets":ar,"liabilities":dr,"total_equity":er,"debt_to_equity":""}
    if not close_value(assets,baseline["assets"]) or not close_value(debt,baseline["liabilities"]):
        return {},dict.fromkeys([*values,"debt_to_equity"],"conflict_with_validated_balance")
    if "source_value_conflict" in {ar,dr,er}:
        return {},dict.fromkeys([*values,"debt_to_equity"],"source_value_conflict")
    if assets and assets.amount<0 or debt and debt.amount<0:
        return {},dict.fromkeys([*values,"debt_to_equity"],"negative_assets_or_liabilities")
    if assets and debt:
        derived = assets.amount-debt.amount
        legs = assets.inputs+(("subtract",debt.inputs[0][1]),)
        if total:
            allowed = sum(e.precision for _,e in legs+total.inputs)/2
            if abs(derived-total.amount)>allowed:
                return {},dict.fromkeys([*values,"debt_to_equity"],"accounting_identity_disagreement")
        else:
            values["total_equity"] = Recovered(derived,legs,"same_receipt_assets_less_liabilities")
            reasons["total_equity"] = ""
        if derived<=0:
            reasons["debt_to_equity"] = "nonpositive_equity_denominator"
        else:
            values["debt_to_equity"] = Recovered(debt.amount/derived,legs,"step24_assets_less_liabilities")
    else:
        reasons["debt_to_equity"] = ar or dr
    return {k:v for k,v in values.items() if v is not None},reasons
