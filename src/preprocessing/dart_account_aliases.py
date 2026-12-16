"""Exact account aliases and statement contexts used by DART valuation inputs."""

ACCOUNT_MAPPING_VERSION = 2
ACCOUNT_ALIASES = {
    "ppe_purchases": (
        ("PurchaseOfPropertyPlantAndEquipment", "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"),
        ("유형자산의취득", "유형자산취득"),
        ("CF",),
    ),
    "intangible_purchases": (
        ("PurchaseOfIntangibleAssets", "PurchaseOfIntangibleAssetsClassifiedAsInvestingActivities"),
        ("무형자산의취득", "무형자산취득"),
        ("CF",),
    ),
    "depreciation": (
        ("DepreciationExpense", "AdjustmentsForDepreciationExpense"),
        ("감가상각비",),
        ("CF",),
    ),
    "amortization": (
        ("AmortisationExpense", "AdjustmentsForAmortisationExpense"),
        ("무형자산상각비",),
        ("CF",),
    ),
    "depreciation_and_amortization": (
        ("DepreciationAndAmortisationExpense", "AdjustmentsForDepreciationAndAmortisationExpense"),
        ("감가상각비및무형자산상각비",),
        ("CF",),
    ),
    "interest_expense": (
        ("InterestExpense", "InterestExpenseFinanceExpense"),
        ("이자비용",),
        ("IS", "CIS"),
    ),
    "trade_payables": (
        ("TradePayables",),
        ("매입채무",),
        ("BS",),
    ),
}
CAPEX_PURCHASES = {"ppe_purchases", "intangible_purchases"}
