"""Check annual RIM numerator discrepancies and refit without the confirmed rows."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import vqcm_baseline_data as data
from . import vqcm_baseline_metrics as metrics
from . import vqcm_baseline_models as models
from .vqcm_feature_selection import sha256


AMOUNTS = "data/processed/filing_and_valuation/10_filing_financials/filing_facts_development_unit_corrected_v3.parquet"
AMOUNTS_SHA256 = "4de11f2a3da9118b829b804b792e0c114115419ca6b88880aefe179a4d972552"
Y = data.Y


def verified_annual_discrepancies(extremes, root, config):
    """Use same-receipt, full-year, current-period won facts for replayed ROE numerators."""
    path = root / AMOUNTS
    digest = sha256(path)
    if digest != AMOUNTS_SHA256:
        raise ValueError("The STEP 10 v3 financial evidence differs from the pinned artifact")
    field = config["rim"]["column"]
    receipt = f"{field}_roe_receipt"
    period = f"{field}_period_end"
    eligible = extremes.loc[extremes.roe_amount_replay_matches & extremes.accounting_scope.eq("CFS"),
                            [*data.KEY, receipt, period, "roe_numerator"]]
    facts = pd.read_parquet(path, columns=[
        "ticker", "rcept_no", "report_period_end", "fiscal_start", "start", "end", "amount",
        "precision_unit", "available_date", "source", "source_check",
    ], filters=[("rcept_no", "in", eligible[receipt].dropna().unique().tolist()),
                ("report_code", "=", "11011"), ("fs_div", "=", "CFS"), ("metric", "=", "parent_net_income"),
                ("currency", "=", "KRW"), ("period_role", "=", "current")])
    facts = facts.loc[(facts.precision_unit == "1") & facts.start.eq(facts.fiscal_start)
                      & facts.end.eq(facts.report_period_end)].copy()
    facts["available_date"] = pd.to_datetime(facts.available_date)
    facts[period] = pd.to_datetime(facts.end)
    facts["annual_parent_net_income_krw"] = pd.to_numeric(facts.amount, errors="raise")
    facts = facts.rename(columns={"ticker": "code", "rcept_no": receipt})
    keys = ["code", receipt, period]
    joined = eligible.merge(facts.drop(columns="amount").drop_duplicates(), on=keys, validate="many_to_one")
    joined = joined.loc[joined.available_date.le(joined.dt)]
    # A positive reported annual amount and the same attributable-income accounting definition
    # give a direct check on the preserved full-year numerator at this receipt.
    annual_rows = joined.loc[joined.annual_parent_net_income_krw.gt(0) & joined.roe_numerator.gt(0)].copy()
    annual_rows["reported_numerator_multiple"] = (
        annual_rows.roe_numerator / annual_rows.annual_parent_net_income_krw
    )
    annual_rows["confirmed_numerator_discrepancy"] = annual_rows.reported_numerator_multiple.ge(1_000)
    return annual_rows, {AMOUNTS: digest}


def exclusion_sensitivity(panel, extremes, forecasts, training, root, config):
    annual, hashes = verified_annual_discrepancies(extremes, root, config)
    field = config["rim"]["column"]
    receipt = f"{field}_roe_receipt"
    period = f"{field}_period_end"
    keys = ["code", receipt, period]
    affected_facts = annual.loc[annual.confirmed_numerator_discrepancy, [
        *keys, "roe_numerator", "annual_parent_net_income_krw", "reported_numerator_multiple", "available_date",
        "source", "source_check",
    ]].drop_duplicates()
    source = pd.read_parquet(root / config["panel"]["path"], columns=[*data.KEY, receipt, period],
                             filters=[*data.history_filter(config), (receipt, "in", affected_facts[receipt].tolist())])
    eligible = panel.reset_index(names="panel_row")
    affected = (eligible[["panel_row", *data.LISTING_KEY, "split", "rim", "S10", Y]].merge(
        source, on=data.KEY, validate="one_to_one"
    ).merge(affected_facts, on=keys, validate="many_to_one").dropna(subset="rim"))
    affected = affected.loc[affected.available_date.le(affected.dt)].copy()
    affected["observed_actual"] = affected[Y].notna()
    affected = affected.drop(columns=Y)
    if affected.empty:
        return annual, affected, pd.DataFrame(), hashes

    active = ~panel.index.isin(affected.panel_row)
    features = config["features_10"]
    sanitized = panel.assign(rim=panel.rim.where(active))
    ranks = data.market_percentiles(sanitized, features)
    fit = panel.index[active & panel.S10 & panel.split.eq("development") & panel[Y].notna()]
    evaluation = panel.index[active & panel.S10 & panel.split.eq("internal_validation")]
    minimum = config["evaluation"]["min_securities"]
    rows = []
    for model_id in ("E5_EN", "E5_LGBM"):
        definition = training.set_index("model_id").loc[model_id]
        algorithm = definition.algorithm
        representation = definition.representation
        params = json.loads(definition.params)
        design = models.representation_design(sanitized, ranks, features, representation)
        with threadpool_limits(limits=config["threads"]):
            processor = models.Preprocessor(representation, algorithm, False,
                                            config["preprocessing"]["clip_quantiles"]).fit(design.loc[fit])
            model, _, converged = models.fit_model(
                algorithm, params, processor.transform(design.loc[fit]), panel.loc[fit, Y], config,
                iterations=int(definition.final_iterations) if algorithm == models.LGBM else None
            )
            prediction = model.predict(processor.transform(design.loc[evaluation]))
        if not converged or len(evaluation) < minimum:
            raise ValueError(f"The fixed-tuning RIM exclusion model failed: {model_id}")
        cleaned = pd.DataFrame(dict(prediction=prediction, actual_return=panel.loc[evaluation, Y],
                                    return_units=True), index=evaluation)
        stored = forecasts[model_id]
        original = stored.loc[stored.prediction_kind.eq("validation")].reindex(evaluation).assign(return_units=True)
        if original.prediction.isna().any():
            raise ValueError("RIM exclusion needs the unfiltered E5 predictions on exactly the retained keys")
        paired = metrics.paired_delta(cleaned, original, panel.month, config)
        rows.append(dict(model_id=model_id, algorithm=algorithm, representation=representation,
                         params=definition.params, original_train_actual=int(definition.fit_rows),
                         retained_train_actual=len(fit), removed_train_actual=int(definition.fit_rows) - len(fit),
                         removed_validation_actual=int((~active & panel.S10 & panel.split.eq("internal_validation")
                                                        & panel[Y].notna()).sum()),
                         retained_evaluation_signals=len(evaluation), **paired))
    return annual, affected, pd.DataFrame(rows), hashes
