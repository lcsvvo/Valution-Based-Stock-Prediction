"""Vectorized, exact checks of independently reconstructed OFS TTM outputs."""

from decimal import Decimal, InvalidOperation, localcontext

import pandas as pd

from src.preprocessing.ofs_periods import FLOWS, KEY

TTM_KEY = [*KEY, "output_metric"]
BRIDGE = {"ytd_bridge_prior_receipt", "ytd_bridge_current_receipt_comparative"}
METHODS = {"four_quarters", *BRIDGE}
DAY = pd.Timedelta(days=1)
DATE_COLUMNS = ["report_period_end", "output_start", "output_end", "component_start", "component_end",
                "source_start", "source_end"]
TERM_COLUMNS = [
    "corp_code", "output_metric", "rcept_no", "method", "component", "input_role", "source_rcept_no",
    "source_metric", "source_amount", "source_currency", "source_period_role", *DATE_COLUMNS,
]


def _mon_start(end, months):
    return (end.dt.to_period("M") - (months - 1)).dt.to_timestamp()


def _exact_amount(value):
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    return amount if amount.is_finite() else None


def _quarter_checks(terms):
    """Check four distinct adjacent periods and the signed source facts for each quarter."""
    if terms.empty:
        return 0, 0
    spans = [*TTM_KEY, "component_start", "component_end"]
    q = terms.assign(
        add=terms.input_role.eq("add"),
        subtract=terms.input_role.eq("subtract"),
        direct=terms.input_role.eq("add") & terms.source_start.eq(terms.component_start)
               & terms.source_end.eq(terms.component_end),
        later_ytd=terms.input_role.eq("add") & terms.source_start.lt(terms.component_start)
                  & terms.source_end.eq(terms.component_end),
        earlier_ytd=terms.input_role.eq("subtract") & terms.source_start.lt(terms.component_start)
                    & terms.source_end.eq(terms.component_start - DAY),
        add_start=terms.source_start.where(terms.input_role.eq("add")),
        sub_start=terms.source_start.where(terms.input_role.eq("subtract")),
        current=terms.source_period_role.eq("current"),
    )
    q = q.groupby(spans, sort=False, dropna=False).agg(
        rows=("component", "size"), adds=("add", "sum"), subtracts=("subtract", "sum"),
        direct=("direct", "sum"), later_ytd=("later_ytd", "sum"), earlier_ytd=("earlier_ytd", "sum"),
        add_start=("add_start", "max"), sub_start=("sub_start", "max"),
        current=("current", "sum"),
    ).reset_index()
    direct = q.rows.eq(1) & q.direct.eq(1)
    difference = (q.rows.eq(2) & q.adds.eq(1) & q.subtracts.eq(1) & q.later_ytd.eq(1)
                  & q.earlier_ytd.eq(1) & q.add_start.eq(q.sub_start))
    invalid_terms = q.loc[(~(direct | difference)) | q.current.ne(q.rows), TTM_KEY].drop_duplicates()

    q = q.sort_values([*TTM_KEY, "component_end"])
    windows = q.groupby(TTM_KEY, sort=False, dropna=False)
    previous_end = windows.component_end.shift()
    valid_span = q.component_end.dt.is_month_end & q.component_start.eq(_mon_start(q.component_end, 3))
    adjacent = windows.cumcount().eq(0) | q.component_start.eq(previous_end + DAY)
    flawed_spans = q.loc[~(valid_span & adjacent), TTM_KEY]
    sizes = windows.agg(quarters=("rows", "size"), last_end=("component_end", "max")).reset_index()
    flawed_windows = sizes.loc[sizes.quarters.ne(4) | sizes.last_end.ne(sizes.report_period_end), TTM_KEY]
    invalid_windows = pd.concat([flawed_spans, flawed_windows], ignore_index=True).drop_duplicates()
    return len(invalid_windows), len(invalid_terms)


def _bridge_checks(terms):
    """Confirm the reported YTD, previous annual and matching prior YTD are the three bridge terms."""
    if terms.empty:
        return 0, 0
    b = terms.groupby(TTM_KEY, sort=False, dropna=False).agg(
        rows=("component", "size"), anchor_receipt=("rcept_no", "first"), output_start=("output_start", "first"),
        method=("method", "first"),
    )
    for slot, label in ((1, "current"), (2, "annual"), (3, "previous")):
        columns = ["source_start", "source_end", "input_role", "source_period_role", "source_rcept_no"]
        facts = terms.loc[terms.component.eq(slot), [*TTM_KEY, *columns]].drop_duplicates(TTM_KEY, keep=False)
        b = b.join(facts.set_index(TTM_KEY).add_prefix(f"{label}_"))
    report_end = pd.Series(b.index.get_level_values("report_period_end"), index=b.index)
    expected_previous_end = _mon_start(report_end, 12) - DAY
    months = (12 * (b.current_source_end.dt.year - b.current_source_start.dt.year)
              + b.current_source_end.dt.month - b.current_source_start.dt.month + 1)
    exact_period = (
        b.current_source_end.eq(report_end) & b.current_source_end.dt.is_month_end
        & b.current_source_start.dt.is_month_start & months.isin([3, 6, 9, 12])
        & b.annual_source_end.eq(b.current_source_start - DAY) & b.annual_source_end.dt.is_month_end
        & b.annual_source_start.eq(_mon_start(b.annual_source_end, 12))
        & b.previous_source_start.eq(b.annual_source_start) & b.previous_source_end.eq(expected_previous_end)
        & b.output_start.eq(expected_previous_end + DAY)
    )
    previous_role = b.method.map({
        "ytd_bridge_prior_receipt": "current", "ytd_bridge_current_receipt_comparative": "comparative",
    })
    exact_terms = (
        b.rows.eq(3) & b.current_input_role.eq("add") & b.annual_input_role.eq("add")
        & b.previous_input_role.eq("subtract")
        & b.current_source_period_role.eq("current") & b.annual_source_period_role.eq("current")
        & b.previous_source_period_role.eq(previous_role)
        & b.current_source_rcept_no.eq(b.anchor_receipt) & b.annual_source_rcept_no.ne(b.anchor_receipt)
        & b.previous_source_rcept_no.eq(b.anchor_receipt).eq(previous_role.eq("comparative"))
    )
    return int((~exact_period.fillna(False)).sum()), int((~exact_terms.fillna(False)).sum())


def ttm_checks(panel, lineage):
    """Reconstruct TTM independently on the audited output keys; no per-output Python grouping."""
    expected = []
    ttm_columns = [f"{metric}_ttm" for metric in FLOWS]
    for name in ttm_columns:
        columns = [*KEY, name, f"{name}_currency", f"{name}_method"]
        expected.append(panel.loc[panel[name].notna(), columns].rename(columns={
            name: "value", f"{name}_currency": "currency", f"{name}_method": "value_method",
        }).assign(output_metric=name))
    expected = pd.concat(expected, ignore_index=True)
    terms = lineage.loc[lineage.output_metric.isin(ttm_columns), TERM_COLUMNS].copy()
    for column in DATE_COLUMNS:
        terms[column] = pd.to_datetime(terms[column], errors="coerce").astype("datetime64[ns]")
    expected["report_period_end"] = pd.to_datetime(expected.report_period_end).astype("datetime64[ns]")
    if terms.empty:
        return {
            "invalid_ttm_continuity": 0, "ttm_lineage_currencies_mixed": 0,
            "ttm_from_lineage_amount_differs": len(expected), "invalid_ttm_input_terms": 0,
        }

    amounts = terms.source_amount.map(_exact_amount)
    terms["signed"] = amounts
    subtracts = terms.input_role.eq("subtract") & amounts.notna()
    terms.loc[subtracts, "signed"] = amounts.loc[subtracts].map(Decimal.copy_negate)
    terms["currency_ok"] = terms.source_currency.str.fullmatch(r"[A-Z]{3}").fillna(False)
    terms["term_ok"] = (amounts.notna() & terms.input_role.isin(["add", "subtract"])
                        & terms.source_metric.eq(terms.output_metric.str.removesuffix("_ttm")))
    # Parquet decimals use at most 76 digits. Preserve their exact sums, including sign and fractional currency units.
    with localcontext() as context:
        context.prec = 80
        found = terms.groupby(TTM_KEY, sort=False, dropna=False).agg(
            reconstructed=("signed", "sum"), currency_count=("source_currency", "nunique"),
            selected_currency=("source_currency", "first"), currencies_valid=("currency_ok", "all"),
            methods=("method", "nunique"), method=("method", "first"),
            starts=("output_start", "nunique"), output_start=("output_start", "first"),
            ends=("output_end", "nunique"), output_end=("output_end", "first"), term_ok=("term_ok", "all"),
            slots=("component", "nunique"), term_count=("component", "size"), min_slot=("component", "min"),
            max_slot=("component", "max"),
        ).reset_index()
    checked = expected.merge(found, on=TTM_KEY, how="outer", validate="one_to_one", indicator=True)
    matched = checked._merge.eq("both")
    exact_value = matched & checked.value.map(_exact_amount).eq(checked.reconstructed)
    same_currency = (checked.currency_count.eq(1) & checked.currency.eq(checked.selected_currency)
                     & checked.currencies_valid.eq(True))
    active = checked._merge.ne("left_only")
    well_formed = (checked.methods.eq(1) & checked.method.isin(METHODS)
                   & (~matched | checked.method.eq(checked.value_method))
                   & checked.starts.eq(1) & checked.ends.eq(1)
                   & checked.output_end.eq(checked.report_period_end) & checked.output_end.dt.is_month_end
                   & checked.output_start.eq(_mon_start(checked.output_end, 12)))
    terms_formed = (checked.term_ok.eq(True) & checked.slots.eq(checked.term_count)
                    & checked.min_slot.eq(1) & checked.max_slot.eq(checked.term_count))
    basic_continuity = int((active & ~well_formed.fillna(False)).sum())
    basic_terms = int((active & ~terms_formed.fillna(False)).sum())
    quarter_continuity, quarter_terms = _quarter_checks(terms[terms.method.eq("four_quarters")])
    bridge_continuity, bridge_terms = _bridge_checks(terms[terms.method.isin(BRIDGE)])
    return {
        "invalid_ttm_continuity": basic_continuity + quarter_continuity + bridge_continuity,
        "ttm_lineage_currencies_mixed": int((active & ~same_currency.fillna(False)).sum()),
        "ttm_from_lineage_amount_differs": int((~exact_value.fillna(False)).sum()),
        "invalid_ttm_input_terms": basic_terms + quarter_terms + bridge_terms,
    }
