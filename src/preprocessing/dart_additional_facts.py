"""Retain statement cells and separately qualify exact-receipt financial inputs."""

from collections import defaultdict
from datetime import date
from zipfile import ZipFile

from src.preprocessing.dart_account_aliases import ACCOUNT_ALIASES
from src.preprocessing.dart_additional_collection import receipt_documents
from src.preprocessing.dart_archive_repair_rules import Evidence, Facts, Meta, balance
from src.preprocessing.filing_facts import (
    DATES, SECTION_NUMBER, SECTION_TITLE, TITLES, ParserDiagnostics, account_concept,
    cell_text, compact, document_amount, fiscal_header, header_cells, normalized_label,
    period_columns, statement_metric, statement_sections, statement_unit, table_rows, xml,
)

PARSER_VERSION = "step24-document-1"
XBRL_ACCOUNTS = {
    "CashFlowsFromUsedInOperatingActivities": ("operating_cash_flow", "CF"),
    "ProfitLossBeforeTax": ("profit_before_tax", "IS"),
    "IncomeTaxExpenseContinuingOperations": ("income_tax_expense", "IS"),
    **{concept: (metric, statements[0])
       for metric, (concepts, _, statements) in ACCOUNT_ALIASES.items() for concept in concepts},
}
STATEMENTS = {"재무상태표": "BS", "대차대조표": "BS", "손익계산서": "IS", "포괄손익계산서": "CIS",
              "현금흐름표": "CF", "자본변동표": "SCE"}
STATEMENT_PATH = ("./P|./TITLE|./TABLE|./TABLE-GROUP/P|./TABLE-GROUP/TITLE|./TABLE-GROUP//TABLE|"
                  "./SECTION-3/TABLE|./SECTION-3/P|./INSERTION/LIBRARY/TABLE-GROUP//TABLE")
OTHER_ACCOUNTS = {
    "current_assets": ("CurrentAssets", "유동자산"),
    "noncurrent_assets": ("NoncurrentAssets", "비유동자산"),
    "current_liabilities": ("CurrentLiabilities", "유동부채"),
    "noncurrent_liabilities": ("NoncurrentLiabilities", "비유동부채"),
    "cash_and_equivalents": ("CashAndCashEquivalents", "현금및현금성자산"),
    "inventories": ("Inventories", "재고자산"),
    "trade_receivables": ("TradeReceivables", "매출채권"),
    "property_plant_equipment": ("PropertyPlantAndEquipment", "유형자산"),
    "intangible_assets": ("IntangibleAssetsOtherThanGoodwill", "무형자산"),
    "short_term_debt": ("ShorttermBorrowings", "단기차입금"),
    "long_term_debt": ("LongtermBorrowings", "장기차입금"),
    "retained_earnings": ("RetainedEarnings", "이익잉여금"),
    "cost_of_sales": ("CostOfSales", "매출원가"),
    "gross_profit": ("GrossProfit", "매출총이익", "매출총손실"),
    "selling_general_admin": ("SellingGeneralAdministrativeExpenses", "판매비와관리비", "판매비및관리비"),
    "finance_income": ("FinanceIncome", "금융수익"),
    "finance_costs": ("FinanceCosts", "금융비용"),
    "profit_before_tax": ("ProfitLossBeforeTax", "법인세차감전순이익", "법인세비용차감전순이익"),
    "income_tax_expense": ("IncomeTaxExpenseContinuingOperations", "법인세비용"),
    "basic_eps": ("BasicEarningsLossPerShare", "기본주당이익", "기본주당순이익", "기본주당손익"),
    "diluted_eps": ("DilutedEarningsLossPerShare", "희석주당이익", "희석주당순이익", "희석주당손익"),
    "operating_cash_flow": ("CashFlowsFromUsedInOperatingActivities", "영업활동현금흐름", "영업활동으로인한현금흐름"),
    "investing_cash_flow": ("CashFlowsFromUsedInInvestingActivities", "투자활동현금흐름", "투자활동으로인한현금흐름"),
    "financing_cash_flow": ("CashFlowsFromUsedInFinancingActivities", "재무활동현금흐름", "재무활동으로인한현금흐름"),
    "ppe_purchases": ("PurchaseOfPropertyPlantAndEquipment", "유형자산의취득", "유형자산취득"),
    "dividends_paid": ("DividendsPaid", "배당금지급", "배당금의지급", "현금배당금지급"),
    "opening_cash": ("기초현금및현금성자산", "기초의현금및현금성자산"),
    "closing_cash": ("기말현금및현금성자산", "기말의현금및현금성자산"),
    "issued_shares": ("NumberOfSharesIssued", "발행주식수", "발행주식총수"),
    "treasury_shares": ("NumberOfTreasuryShares", "자기주식수"),
    "weighted_average_shares": ("WeightedAverageNumberOfSharesOutstandingBasic", "가중평균유통주식수"),
    "book_value_per_share": ("주당순자산", "주당순자산가치"),
    "dividend_per_share": ("DividendsPerShare", "주당현금배당금", "주당배당금"),
}
ACCOUNT_LOOKUP = {normalized_label(alias): metric for metric, aliases in OTHER_ACCOUNTS.items() for alias in aliases}
SCOPED_CONCEPTS = {(statement, concept.lower()): metric
                   for metric, (concepts, _, statements) in ACCOUNT_ALIASES.items()
                   for statement in statements for concept in concepts}
SCOPED_LABELS = {(statement, normalized_label(label)): metric
                 for metric, (_, labels, statements) in ACCOUNT_ALIASES.items()
                 for statement in statements for label in labels}
PER_SHARE = {"basic_eps", "diluted_eps", "book_value_per_share", "dividend_per_share"}
SHARES = {"issued_shares", "treasury_shares", "weighted_average_shares"}


def account_name(account, label, scope, statement):
    if statement in {"BS", "IS", "CIS"}:
        metric = statement_metric(account, label, scope, "IS" if statement == "CIS" else statement,
                                  include_balance_totals=True)
        if metric:
            return metric
    prefix, concept = account_concept(account)
    mapped = ACCOUNT_LOOKUP.get(normalized_label(concept)) if prefix.startswith(("ifrs", "dart")) else None
    return mapped or ACCOUNT_LOOKUP.get(normalized_label(label))


def valuation_account(account, label, scope, statement):
    mapped = account_name(account, label, scope, statement)
    if mapped:
        return mapped
    prefix, concept = account_concept(account)
    if prefix in {"ifrs", "ifrs-full", "dart"}:
        mapped = SCOPED_CONCEPTS.get((statement, concept.lower()))
    return mapped or SCOPED_LABELS.get((statement, normalized_label(label)))


def date_matches(text):
    try:
        return [date(*map(int, item.groups())) for item in DATES.finditer(text)]
    except ValueError:
        return []


def statement_tables(root):
    for section in root.iter():
        if not isinstance(section.tag, str) or not section.tag.startswith("SECTION"):
            continue
        title = SECTION_NUMBER.sub("", compact(section.findtext("TITLE") or ""))
        match = SECTION_TITLE.fullmatch(title)
        if not match:
            continue
        section_scope = "CFS" if "연결" in match.groups() else "OFS"
        scope, kind, preamble = section_scope, None, []
        for node in section.xpath(STATEMENT_PATH):
            rows = table_rows(node) if node.tag == "TABLE" else []
            if node.tag == "TABLE" and (not rows or not len(rows[0])):
                continue
            first = cell_text(rows[0][0]) if rows else cell_text(node)
            heading = TITLES.fullmatch(SECTION_NUMBER.sub("", compact(first)))
            if heading:
                qualifier = heading[1] or heading[3]
                declared = "CFS" if qualifier == "연결" else "OFS" if qualifier else section_scope
                scope = declared if declared == section_scope and not (heading[1] and heading[3] and heading[1] != heading[3]) else None
                kind = STATEMENTS[heading[2]]
                preamble = []
            if not kind or not scope:
                continue
            if rows and (any(fiscal_header(row) for row in rows[:6]) or
                         kind == "SCE" and any(len(row) > 2 for row in rows[:8])):
                yield scope, kind, preamble, node, rows
                kind = None
            elif rows and len(rows) <= 12 and all(len(row) <= 2 for row in rows):
                preamble.extend(cell_text(row) for row in rows)
            elif not rows and first:
                preamble.append(first)


def duration_role(start, end, report_end, periods):
    endings = sorted({period[1] for period in periods if period[1] <= report_end}, reverse=True)
    role = ("current" if end == report_end else "prior" if len(endings) > 1 and end == endings[1]
            else "prior_prior" if len(endings) > 2 and end == endings[2] else "unresolved")
    if not start:
        return "instant", role
    months = (end.year - start.year) * 12 + end.month - start.month + 1
    subtype = "quarter" if months == 3 else "year" if months == 12 else "cumulative" if months in {6, 9} else "duration"
    return subtype, role


def target_periods(kind, header, rows, report_end):
    dates = date_matches(header)
    step = 1 if kind == "BS" else 2
    periods = [(None if step == 1 else dates[i], dates[i + step - 1])
               for i in range(0, len(dates), step)] if len(dates) % step == 0 else []
    if (not periods or periods[0][1] != report_end or
            any(end > report_end or (start and start > end) for start, end in periods)):
        return [], {}
    column_periods = {column: (start, end) for start, end, columns in period_columns(rows[:6], periods)
                      for column in columns}
    return periods, column_periods


def table_facts(scope, kind, preamble, table, rows, report_end):
    header = "\n".join([*preamble, table.get("UNIT", "")])
    unit = statement_unit(header)
    periods, column_periods = target_periods(kind, header, rows, report_end)
    all_cells = list(header_cells(rows))
    sce_headers = defaultdict(list)
    sce_period = None
    for index, (row, cells) in enumerate(zip(rows, all_cells), start=1):
        if not len(row):
            continue
        label = cell_text(cells[0]) if 0 in cells else ""
        if kind == "SCE" and all(el.tag == "TH" for el in row):
            for col, cell in cells.items():
                title = cell_text(cell)
                if col > 0 and title and title not in sce_headers[col]:
                    sce_headers[col].append(title)
            continue
        if kind == "SCE":
            row_dates = date_matches(label)
            if len(row_dates) == 1:
                row_date = row_dates[0]
                interval = next(((start, end) for start, end in periods if row_date in {start, end}), None)
                if "기초" in label:
                    sce_period = interval
                elif "기말" in label:
                    sce_period = interval if interval == sce_period else None
        if not label or all(el.tag == "TH" for el in row) or fiscal_header(row):
            continue
        emitted = {cells.get(0)}
        for col, cell in cells.items():
            if cell in emitted or cell not in row or cell.tag == "TH":
                continue
            emitted.add(cell)
            amount = document_amount(cell)
            if amount is None:
                continue
            context = cell.get("ACODE", "").split("|")
            identifier = context[0]
            detail = " / ".join(sce_headers[col]) if kind == "SCE" else ""
            metric = account_name(identifier, label, scope, kind)
            currency, scale, source_unit = unit or (None, None, None)
            if metric in SHARES | PER_SHARE:
                # A monetary table's scale does not establish units of share or per-share cells.
                currency = scale = None
            wrong_scope = len(context) > 1 and ("SeparateMember" if scope == "CFS" else "ConsolidatedMember") in context[1]
            wrong_currency = currency and len(context) > 3 and context[3] and context[3] != currency
            if wrong_scope or wrong_currency:
                currency = scale = None
            period = sce_period if kind == "SCE" else column_periods.get(col)
            start, end = period or (None, None)
            kind_of_period, role = duration_role(start, end, report_end, periods) if period else (None, None)
            if kind == "SCE" and period and date_matches(label):
                start, end = None, date_matches(label)[0]
                kind_of_period = "instant"
            yield dict(fs_div=scope, sj_div=kind, account_id=identifier, account_nm=label,
                       normalized_account=metric, account_detail=detail, period_start=start, period_end=end,
                       period_type=kind_of_period, value_role=role, raw_amount=cell_text(cell),
                       normalized_amount=str(amount * scale) if scale is not None else None, currency=currency,
                       scale=scale, source_unit=source_unit, source_table=str(table.sourceline),
                       source_location=f"line {cell.sourceline} row {index} column {col + 1}",
                       validation_status="scope_conflict" if wrong_scope else "currency_conflict" if wrong_currency else
                       "period_unverified" if not period else "unit_unverified" if scale is None else "parsed")


def parse_document(path, metadata, checksum):
    number = metadata["rcept_no"]
    report_end = date.fromisoformat(metadata["period_end"])
    with ZipFile(path) as archive:
        contents = [(member, xml(archive.read(member), recover=True)) for member in receipt_documents(archive, number)]
    if not any(root is not None for _, root in contents):
        raise ValueError("unrecognized filing XML")
    identity = dict(corp_code=metadata["corp_code"], stock_code=metadata["stock_code"], rcept_no=number,
                    receipt_date=date.fromisoformat(metadata["receipt_date"]),
                    available_on=date.fromisoformat(metadata["available_on"]), bsns_year=int(metadata["fiscal_year"]),
                    reprt_code=metadata["report_code"], source_sha256=checksum,
                    parser_version=PARSER_VERSION)
    long, verified = [], []
    audit = ParserDiagnostics(include_balance_totals=True)
    for member, root in contents:
        if root is None:
            continue
        long.extend(identity | {"source_document": member} | row
                    for table in statement_tables(root) for row in table_facts(*table, report_end))
        verified.extend(statement_sections(root, member, report_end, audit, include_components=True))
    core, findings = qualify(verified, identity, report_end, metadata["scopes"], audit)
    for row in core:
        row["source_document"] = row["source_location"].split(":", 1)[0]
    return long, core, findings


def qualify(verified, identity, report_end, target_scopes, audit):
    number = identity["rcept_no"]
    meta = Meta(identity["corp_code"], number, identity["receipt_date"], identity["available_on"], report_end,
                identity["reprt_code"])
    values = Facts()
    for fact in verified:
        values.add(Evidence(number, fact.fs_div, fact.metric, fact.start, fact.end, fact.currency, fact.amount,
                            fact.precision_unit, "zip", number + ".zip", fact.reference, fact.account_id,
                            fact.account_name, fact.source_unit, fact.statement))
    outcomes = {}
    for scope in {f.fs_div for f in verified} | set(target_scopes):
        recovered, reasons = balance(values, meta, scope, {"assets": None, "liabilities": None})
        is_conflict = any(reason in {"accounting_identity_disagreement", "source_value_conflict",
                                    "negative_assets_or_liabilities"} for reason in reasons.values())
        direct = recovered.get("total_equity")
        outcomes[scope] = dict(scope=scope, assets="assets" in recovered, liabilities="liabilities" in recovered,
                               direct_equity=bool(direct and direct.method == "reported"), conflicting=is_conflict,
                               debt_ratio="debt_to_equity" in recovered, reasons=reasons)
    core = []
    for fact in dict.fromkeys(verified):
        row = outcomes[fact.fs_div]
        blocked = row["conflicting"] and fact.start is None and fact.end == report_end
        core.append(identity | dict(fs_div=fact.fs_div, normalized_account=fact.metric, period_start=fact.start,
                    period_end=fact.end, currency=fact.currency, normalized_amount=str(fact.amount),
                    precision_unit=str(fact.precision_unit), account_id=fact.account_id, account_nm=fact.account_name,
                    source_unit=fact.source_unit, source_table=fact.statement, source_location=fact.reference,
                    validation_status="balance_conflict" if blocked else "eligible"))
    return core, dict(scopes=outcomes, diagnostics=dict(audit.reasons), strict_rows=len(core))
