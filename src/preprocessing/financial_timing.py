"""Calendar-month time limits for point-in-time accounting data."""

import pandas as pd


def within(date, period, months):
    """Look back calendar months from the investment day, including the boundary."""
    deadline = period + pd.DateOffset(months=months)
    deadline = deadline.where(~period.dt.is_month_end, deadline + pd.offsets.MonthEnd(0))
    return period.le(date) & date.le(deadline)
