"""Receipt-specific financial facts from XBRL instances and disclosure statements."""

import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation

import pandas as pd
from lxml import etree

REVENUE, OPERATING, INCOME, EQUITY = "revenue", "operating_income", "parent_net_income", "parent_equity"
METRICS = (REVENUE, OPERATING, INCOME, EQUITY)
OF_INCOME, OF_EQUITY = "separate_net_income", "separate_equity"
TOTAL_INCOME, NCI_INCOME = "consolidated_net_income", "noncontrolling_net_income"
TOTAL_EQUITY, NCI_EQUITY = "consolidated_equity", "noncontrolling_equity"
COMPONENTS = {TOTAL_INCOME, NCI_INCOME, TOTAL_EQUITY, NCI_EQUITY}
ASSETS, LIABILITIES = "total_assets", "total_liabilities"
BALANCE_TOTAL_CODES = {"Assets": ASSETS, "Liabilities": LIABILITIES}
BALANCE_TOTAL_LABELS = {
    "자산총계": ASSETS, "자산합계": ASSETS, "totalassets": ASSETS,
    "부채총계": LIABILITIES, "부채합계": LIABILITIES, "totalliabilities": LIABILITIES,
}
BALANCE_METRICS = {EQUITY, OF_EQUITY, TOTAL_EQUITY, NCI_EQUITY, ASSETS, LIABILITIES}
CODES = {
    "Revenue": REVENUE, "RevenueFromOrdinaryActivities": REVENUE, "OperatingRevenue": REVENUE,
    "OperatingIncomeLoss": OPERATING, "ProfitLossFromOperatingActivities": OPERATING,
    "ProfitLossAttributableToOwnersOfParent": INCOME, "EquityAttributableToOwnersOfParent": EQUITY,
    "ProfitLoss": TOTAL_INCOME, "Equity": TOTAL_EQUITY,
    "ProfitLossAttributableToNoncontrollingInterests": NCI_INCOME, "NoncontrollingInterests": NCI_EQUITY,
}
TITLES = re.compile(
    r"(?:분기|반기)?(연결|별도|개별)?(?:분기|반기)?"
    r"(재무상태표|대차대조표|포괄손익계산서|손익계산서|자본변동표|현금흐름표)"
    r"(?:\((연결|별도|개별)\)|\(단위[:：].*\))?$"
)
SECTION_TITLE = re.compile(r"(연결|별도|개별)?재무제표(?:\((연결|별도|개별)\))?$")
SECTION_NUMBER = re.compile(r"^(?:(?:[IVX]+|[가-하]|\d+(?:[.-]\d+)*)[.)]|\(\d+\))")
LEGACY_ROMAN_PREFIX = re.compile(r"^([IVXl]*l[IVXl]*)[.)](?=[가-힣])")
ROMAN_ORDINAL = re.compile(r"X{0,3}(?:IX|IV|V?I{0,3})")
FISCAL_HEADING = re.compile(
    r"^(?:제?\d+(?:기(?:\([당전]+\))?|(?:\([당전]+\))?(?:기|\d분기|반기))|"
    r"당기|전기|전전기|당분기|전분기|당반기|전반기)"
)
DATES = re.compile(r"(?<!\d)(\d{4})(?:\s*[./-]\s*|\s*년\s*)(\d{1,2})(?:\s*[./-]\s*|\s*월\s*)(\d{1,2})(?!\d)")
UNIT = re.compile(r"단위\s*[:：]?\s*([^)\]\n;]+)", re.I)
SCALE = {"": 1, "천": 1000, "백만": 1000000, "억": 100000000}
CURRENCIES = {
    "원": "KRW", "원화": "KRW", "미국달러": "USD", "미달러": "USD", "미화": "USD",
    "위안": "CNY", "위안화": "CNY", "인민폐": "CNY", "인민폐위안": "CNY", "RMB": "CNY",
    "홍콩달러": "HKD", "엔": "JPY", "유로": "EUR",
}
FOREIGN_CURRENCIES = "USD|EUR|JPY|CNY|HKD|TWD|GBP|SGD|CAD|AUD|CHF|INR|VND|IDR|THB|MYR|PHP|NZD"
QUARTER = {"11013": 1, "11012": 2, "11014": 3, "11011": 4}
XLINK = "{http://www.w3.org/1999/xlink}"
ISO4217 = "http://www.xbrl.org/2003/iso4217"
PROFIT = r"(?:(?:당기|당분기|당반기|연결|분기|반기))*순(?:이익|손실|손익)(?:\((?:손실|이익|손익)\))?"
OWNER = r"(?:지배(?:기업|회사)(?:의)?(?:소유주?|주주)?|지배주주|모기업(?:의)?(?:소유주?)?)"
NCI = r"(?:비지배(?:지분|주주(?:지분)?|기업소유지분))"
COMPREHENSIVE = re.compile(r"포괄(?:손익|이익|손실)|comprehensive(?:income|loss)", re.I)
OPERATING_REVENUE = {"영업수익", "영업수익(매출액)", "operatingrevenue"}
REVENUE_LABELS = {"매출액", "매출", "수익(매출액)", "수익(매출)", "revenue", "sales", "netsales"}
OPERATING_LABELS = {
    "영업이익", "영업이익(손실)", "영업손익", "영업손실", "영업손실(이익)", "영업이익(영업손실)",
    "영업손실(영업이익)", "영업이익(손익)", "operatingprofit", "operatingincome", "operatingprofit(loss)",
    "profit(loss)fromoperatingactivities",
}
# Loss-first labels print a loss as a positive amount; the bracketed alternative carries the profit.
LOSS_FIRST_OPERATING = {"영업손실(이익)", "영업손실(영업이익)"}
LOSS_ONLY_OPERATING = {"영업손실", "operatingloss"}


def signed_operating_amount(label, value):
    """Restore the economic sign of a printed operating amount from its loss-first label."""
    if label in LOSS_FIRST_OPERATING:
        return -value
    if label in LOSS_ONLY_OPERATING and value > 0:
        return -value
    return value


@dataclass(frozen=True)
class Fact:
    fs_div: str
    metric: str
    start: date | None
    end: date
    currency: str
    amount: Decimal
    precision_unit: Decimal
    source: str
    reference: str
    account_id: str = ""
    account_name: str = ""
    source_unit: str = ""
    statement: str = ""

    @property
    def key(self):
        return self.fs_div, self.metric, self.start, self.end, self.currency


@dataclass
class ParserDiagnostics:
    reasons: Counter = field(default_factory=Counter)
    account_mapping: Counter = field(default_factory=Counter)
    scopes: set = field(default_factory=set)
    statement_currencies: dict = field(default_factory=lambda: defaultdict(set))
    cfs_absence_evidence: set = field(default_factory=set)
    include_balance_totals: bool = False
    separate_only_document: bool = False

    @property
    def ofs_only_confirmed(self):
        return bool(self.cfs_absence_evidence and "OFS" in self.scopes and "CFS" not in self.scopes)

    def account(self, source, scope, statement, account_id, label, metric):
        if account_id or label:
            self.account_mapping[(source, scope, statement, account_id, label, metric or "unmapped")] += 1


def compact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def normalized_label(text):
    label = compact(text)
    legacy = LEGACY_ROMAN_PREFIX.match(label)
    if legacy and ROMAN_ORDINAL.fullmatch(legacy[1].replace("l", "I")):
        label = label[legacy.end():]
    else:
        label = SECTION_NUMBER.sub("", label)
    return re.sub(r"\((?:주석?|note)\.?[\d,./·\-]+\)$", "", label, flags=re.I).casefold()


def account_concept(account_id):
    """Separate taxonomy prefix from the local concept without rewriting extension IDs."""
    match = re.match(r"^([^_:]+)[_:](.+)$", account_id)
    return (match[1].lower(), match[2]) if match else ("", account_id)


def label_metric(text, scope, balance=False, income_attribution=False, *, attribution=None,
                 allow_operating_revenue=True):
    label = normalized_label(text)
    attribution = attribution or ("profit" if income_attribution else None)
    if scope not in {"CFS", "OFS"} or any(s in label for s in ("주당", "계속영업", "중단영업")):
        return None
    if balance:
        if label in {"자본총계", "자본합계", "자본계", "자본", "totalequity", "equity"}:
            return TOTAL_EQUITY if scope == "CFS" else OF_EQUITY
        if scope == "CFS":
            if re.fullmatch(rf"{OWNER}(?:에게|에)?(?:귀속(?:되는)?)?(?:자본(?:총계|합계)?|지분(?:합계)?)", label):
                return EQUITY
            if label in {"자본중지배기업소유주지분", "equityattributabletoownersoftheparent",
                         "equityattributabletoownersofparent"}:
                return EQUITY
            if re.fullmatch(rf"{NCI}(?:에게|에)?(?:귀속(?:되는)?)?(?:자본)?", label) or label == "noncontrollinginterests":
                return NCI_EQUITY
        return None
    if label in REVENUE_LABELS or (allow_operating_revenue and label in OPERATING_REVENUE):
        return REVENUE
    if label in OPERATING_LABELS:
        return OPERATING
    if COMPREHENSIVE.search(label) or attribution == "comprehensive":
        return None
    if re.fullmatch(PROFIT, label) or label in {"profit(loss)", "profitorloss", "netincome", "netloss"}:
        return TOTAL_INCOME if scope == "CFS" else OF_INCOME
    if scope != "CFS":
        return None
    for party, metric in ((OWNER, INCOME), (NCI, NCI_INCOME)):
        attribution_name = rf"{party}(?:에게|에)?(?:귀속(?:되는)?)?(?:지분)?"
        if re.fullmatch(rf"{attribution_name}{PROFIT}|{PROFIT}(?:의)?귀속{attribution_name}", label):
            return metric
        if attribution == "profit" and re.fullmatch(attribution_name, label):
            return metric
    if label in {"profit(loss)attributabletoownersoftheparent", "profit(loss)attributabletoownersofparent",
                 "netincomeattributabletoownersoftheparent"}:
        return INCOME
    if label in {"profit(loss)attributabletononcontrollinginterests", "netincomeattributabletononcontrollinginterests"}:
        return NCI_INCOME
    return None


def statement_metric(account_id, account_name, fs_div, statement_type, *, attribution=None,
                     allow_operating_revenue=False, include_balance_totals=False):
    """Map exact taxonomy IDs and statement-aware labels to research accounts."""
    if fs_div not in {"CFS", "OFS"} or statement_type not in {"BS", "IS", "CIS"}:
        return None
    prefix, concept = account_concept(account_id or "")
    if include_balance_totals and statement_type == "BS":
        named = BALANCE_TOTAL_LABELS.get(normalized_label(account_name or ""))
        if prefix in {"ifrs-full", "ifrs", "dart"}:
            if concept in BALANCE_TOTAL_CODES:
                standard = BALANCE_TOTAL_CODES[concept]
                return standard if named in {None, standard} else None
            if named:
                return None
        elif named:
            return named
    if prefix in {"ifrs-full", "ifrs", "dart"}:
        if COMPREHENSIVE.search(concept):
            return None
        metric = CODES.get(concept)
        if metric in {TOTAL_INCOME, TOTAL_EQUITY} and fs_div == "OFS":
            metric = OF_INCOME if metric == TOTAL_INCOME else OF_EQUITY
        if metric:
            compatible = (metric in BALANCE_METRICS) == (statement_type == "BS")
            cfs_metric = metric in COMPONENTS | {INCOME, EQUITY}
            if not compatible or (cfs_metric and fs_div != "CFS"):
                return None
            if attribution == "comprehensive" and metric in {INCOME, NCI_INCOME, TOTAL_INCOME, OF_INCOME}:
                return None
            return metric
    return label_metric(account_name or "", fs_div, statement_type == "BS", attribution=attribution,
                        allow_operating_revenue=allow_operating_revenue)


def xml(raw, recover=False):
    if recover:
        # Some legacy original documents declare UTF-8 but contain CP949 bytes.
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            decoded = raw.decode("cp949", errors="replace")
            raw = re.sub(r"(<\?xml[^>]*encoding=['\"])[^'\"]+", r"\g<1>utf-8", decoded, count=1).encode()
    parser = etree.XMLParser(no_network=True, resolve_entities=False, load_dtd=False, recover=recover)
    return etree.fromstring(raw, parser)


def xbrl_xml(raw):
    try:
        return xml(raw)
    except etree.XMLSyntaxError as error:
        # DART issued some instances with a consulting-firm name in this unused namespace declaration.
        if "xmlns:XBRLConsultingFirm:" not in str(error):
            raise
        raw = re.sub(rb'''\bxmlns:XBRLConsultingFirm=(["'])[^"']*\1''',
                     b'xmlns:XBRLConsultingFirm="urn:dart:unused-consulting-firm"', raw, count=1)
        return xml(raw)


def korean_labels(zipped):
    values = defaultdict(set)
    for name in zipped.namelist():
        if not re.search(r"(?:^|/)lab[^/]*[-_]ko(?:[_-]\d{4}-\d\d-\d\d)?\.xml$|_lab[-_]ko\.xml$", name.lower()):
            continue
        for link in xbrl_xml(zipped.read(name)).iter("{*}labelLink"):
            locations = {e.get(XLINK + "label"): e.get(XLINK + "href", "").split("#")[-1].split("_", 1)[-1]
                         for e in link.findall("{*}loc")}
            labels = {e.get(XLINK + "label"): e.text for e in link.findall("{*}label")
                      if e.text and e.get(XLINK + "role", "").rsplit("/", 1)[-1] in {"label", "terseLabel"}}
            for arc in link.findall("{*}labelArc"):
                concept, label = locations.get(arc.get(XLINK + "from")), labels.get(arc.get(XLINK + "to"))
                if concept and label:
                    values[concept].add(label)
    return values


def statement_context(context, corp):
    if context.findtext(".//{*}identifier", "").strip() != corp:
        return None
    if context.find(".//{*}typedMember") is not None:
        return None
    scope, parents = None, False
    for member in context.iter("{*}explicitMember"):
        axis = member.get("dimension", "").split(":")[-1]
        value = (member.text or "").strip().split(":")[-1]
        if axis == "ConsolidatedAndSeparateFinancialStatementsAxis" and value in {"ConsolidatedMember", "SeparateMember"}:
            scope = "CFS" if value == "ConsolidatedMember" else "OFS"
        elif axis == "ComponentsOfEquityAxis" and value == "EquityAttributableToOwnersOfParentMember":
            parents = True
        else:
            return None
    start = context.findtext("{*}period/{*}startDate")
    end = context.findtext("{*}period/{*}endDate") or context.findtext("{*}period/{*}instant")
    if scope and end:
        return scope, parents, date.fromisoformat(start) if start else None, date.fromisoformat(end)
    return None


def currency_units(root):
    """Map unit IDs to ISO 4217 currencies. Non-monetary and divided units are omitted."""
    units = {}
    for unit in root.findall("{*}unit"):
        measures = unit.findall("{*}measure")
        if len(measures) == 1:
            prefix, _, currency = (measures[0].text or "").strip().partition(":")
            if (measures[0].nsmap.get(prefix) == ISO4217 or prefix == "iso4217") and re.fullmatch(r"[A-Z]{3}", currency):
                units[unit.get("id")] = currency
    return units


def xbrl_facts(path, corp, report_end, *, diagnostics=None, include_components=False):
    audit = diagnostics if diagnostics is not None else ParserDiagnostics()
    facts = []
    with zipfile.ZipFile(path) as zipped:
        labels = None
        for name in sorted(zipped.namelist()):
            if not name.lower().endswith(".xbrl"):
                continue
            if labels is None:
                labels = korean_labels(zipped)
            root = xbrl_xml(zipped.read(name))
            contexts = {e.get("id"): statement_context(e, corp) for e in root.findall("{*}context")}
            units = currency_units(root)
            for e in root:
                context = contexts.get(e.get("contextRef"))
                currency = units.get(e.get("unitRef"))
                if not e.get("contextRef") or not e.text or not e.get("unitRef"):
                    continue
                if context is None:
                    audit.reasons["xbrl_context_unrecognized"] += 1
                    continue
                if currency is None:
                    audit.reasons["currency_or_unit_unrecognized"] += 1
                    continue
                scope, parents, start, end = context
                if end > report_end or (report_end - end).days > 740:
                    audit.reasons["period_mismatch"] += 1
                    continue
                kind = "BS" if start is None else "IS"
                if end == report_end and not parents:
                    audit.scopes.add(scope)
                concept = etree.QName(e).localname
                label_options = sorted(labels.get(concept, ()))
                account_id = f"{e.prefix}:{concept}" if e.prefix else concept
                if parents:
                    metric = {"ProfitLoss": INCOME, "Equity": EQUITY}.get(concept) if (
                        scope == "CFS" and (e.prefix or "").lower() in {"ifrs", "ifrs-full"}
                    ) else None
                elif (concept in CODES or audit.include_balance_totals and concept in BALANCE_TOTAL_CODES) and (
                    e.prefix or ""
                ).lower() in {"dart", "ifrs", "ifrs-full"}:
                    metric = statement_metric(account_id, "", scope, kind,
                                              include_balance_totals=audit.include_balance_totals)
                elif COMPREHENSIVE.search(concept):
                    metric = None
                else:
                    mapped = {statement_metric(account_id, label, scope, kind, include_balance_totals=audit.include_balance_totals)
                              for label in label_options} - {None}
                    metric = next(iter(mapped)) if len(mapped) == 1 else None
                account_name = label_options[0] if len(label_options) == 1 else ""
                if end == report_end:
                    audit.account("xbrl", scope, kind, account_id, account_name, metric)
                if metric is None or (metric in BALANCE_METRICS) != (start is None):
                    continue
                if metric in COMPONENTS and not include_components:
                    continue
                try:
                    value = Decimal(e.text.strip())
                    # XBRL decimals describes accuracy. The numeric text is already in unitRef units.
                    decimals = e.get("decimals")
                    if decimals is None and not include_components:
                        decimals = "0"
                    if decimals is None:
                        audit.reasons["currency_or_unit_unrecognized"] += 1
                        continue
                    precision = Decimal(10) ** -int(decimals) if decimals != "INF" else Decimal(10) ** min(value.as_tuple().exponent, 0)
                except (ValueError, InvalidOperation, TypeError):
                    continue
                if value.is_finite():
                    facts.append(Fact(scope, metric, start, end, currency, value, precision, "xbrl",
                                      f"{name}:{concept}:{e.get('contextRef')}", account_id, account_name,
                                      currency, f"{name}:{e.get('contextRef')}:{kind}"))
    return facts


def cell_text(cell):
    return " ".join("".join(cell.itertext()).split())


def table_rows(table):
    return table.xpath("./TR|./THEAD/TR|./TBODY/TR|./TFOOT/TR")


def period_columns(header_rows, periods):
    headers = list(header_cells(header_rows))
    for row_no, cells in enumerate(headers):
        groups = [
            (cell_text(cell), tuple(i for i, other in cells.items() if other is cell))
            for cell in dict.fromkeys(cells.values()) if FISCAL_HEADING.match(compact(cell_text(cell)))
        ]
        if not groups:
            continue
        group_periods = [[period] for period in periods]
        if len(groups) != len(group_periods) and all(start for start, _ in periods):
            # An issuer can date each subcolumn above its grouped period header.
            group_periods = []
            for period in periods:
                if group_periods and group_periods[-1][0][1] == period[1]:
                    group_periods[-1].append(period)
                else:
                    group_periods.append([period])
        if len(groups) != len(group_periods):
            continue
        subheader = headers[row_no + 1] if row_no + 1 < len(headers) else {}
        for (name, columns), spans in zip(groups, group_periods):
            start, end = min(spans)
            if len(columns) == 1 and len(spans) == 1:
                yield start, end, columns
            elif start and len(columns) >= 2:
                # A period group may span several DOM columns (blank spacers beside each amount), so each
                # distinct sub-header cell inside the group is one 3-month or cumulative sub-column.
                cells = list(dict.fromkeys(subheader[i] for i in columns if i in subheader))
                sub_columns = [tuple(i for i in columns if subheader.get(i) is cell) for cell in cells]
                order = [compact(cell_text(cell)) for cell in cells]
                if len(cells) != 2 or len(set(order)) != 2 or not set(order) <= {
                        "3개월", "6개월", "9개월", "누적", "당분기", "분기"}:
                    continue
                quarter_start = (pd.Timestamp(end) - pd.offsets.MonthBegin(3)).date()
                for positions, label in zip(sub_columns, order):
                    if label in {"3개월", "당분기", "분기"}:
                        if (pd.Timestamp(end) + pd.offsets.MonthEnd(0)).date() == end and start <= quarter_start:
                            yield quarter_start, end, positions
                    elif label == "누적":
                        if start != quarter_start or len(spans) > 1 or "1분기" in compact(name):
                            yield start, end, positions
                    elif (pd.Timestamp(end) - pd.offsets.MonthBegin(int(label[0]))).date() == start:
                        yield start, end, positions
        return


def document_amount(cell):
    text = compact(cell_text(cell)).replace(",", "").replace("−", "-").replace("△", "-").replace("▲", "-")
    if re.fullmatch(r"\(\d+(?:\.\d+)?\)", text):
        text = "-" + text[1:-1]
    return Decimal(text) if re.fullmatch(r"-?\d+(?:\.\d+)?", text) else None


def statement_unit(header):
    units = {}
    currency_names = "|".join(CURRENCIES)
    for match in UNIT.finditer(header):
        original = re.split(r"[,，]", match[1], maxsplit=1)[0].strip()
        unit = compact(original)
        parsed = re.fullmatch(rf"(천|백만|억)?({currency_names}|KRW|{FOREIGN_CURRENCIES})", unit, re.I)
        if parsed:
            scale, currency = parsed.groups()
            units[(CURRENCIES.get(currency, currency.upper()), SCALE[scale or ""])] = original
    if len(units) == 1:
        (currency, scale), original = next(iter(units.items()))
        return currency, scale, original
    return None


def header_cells(rows):
    """Expand vertical and horizontal header merges into DOM column coordinates."""
    previous = {}
    for row in rows:
        occupied = {column: cell for column, (cell, ttl) in previous.items()}
        previous = {column: (cell, ttl - 1) for column, (cell, ttl) in previous.items() if ttl > 1}
        offset = 0
        for cell in row:
            while offset in occupied:
                offset += 1
            columns = range(offset, offset + int(cell.get("COLSPAN", "1")))
            rowspan = int(cell.get("ROWSPAN", "1"))
            for column in columns:
                occupied[column] = cell
                if rowspan > 1:
                    previous[column] = (cell, rowspan - 1)
            offset += len(columns)
        yield occupied


def statement_facts(table, header, scope, kind, report_end, name, audit, include_components, *, original_line=None):
    balance = kind in {"재무상태표", "대차대조표"}
    sj = "BS" if balance else "IS"
    unit = statement_unit(header + "\n" + table.get("UNIT", ""))
    if not unit:
        audit.reasons["currency_or_unit_unrecognized"] += 1
        return
    currency, scale, source_unit = unit
    step = 1 if balance else 2
    try:
        dates = [date(*map(int, match.groups())) for match in DATES.finditer(header)]
    except ValueError:
        dates = []
    if (len(dates) < step or len(dates) % step or dates[step - 1] != report_end
            or any(day > report_end for day in dates)):
        audit.reasons["period_mismatch"] += 1
        return
    periods = [(None if balance else dates[i], dates[i + step - 1]) for i in range(0, len(dates), step)]
    if any(start and start > end for start, end in periods):
        audit.reasons["period_mismatch"] += 1
        return
    rows = table_rows(table)
    columns = list(period_columns(rows[:6], periods))
    if not columns:
        audit.reasons["quarter_ytd_header_unrecognized"] += 1
        return
    audit.statement_currencies[(scope, sj)].add(currency)
    attribution = None
    line = table.sourceline if original_line is None else original_line
    statement = f"{name}:{kind}:{line}"
    first_financial_line = True
    for row, cells in zip(rows, header_cells(rows)):
        if len(row) < 2:
            continue
        label = cell_text(row[0])
        normalized = normalized_label(label)
        if COMPREHENSIVE.search(normalized):
            attribution = "comprehensive"
        elif "귀속" in normalized and re.search(r"순(?:이익|손실|손익)", normalized) and not re.match(
            rf"^(?:{OWNER}|{NCI})", normalized
        ):
            attribution = "profit"
        elif re.fullmatch(PROFIT, normalized):
            attribution = "profit"
        elif re.match(r"주당|기본주당|희석주당", normalized):
            attribution = None
        monetary_cells = [cells[i] for _, _, positions in columns for i in positions if i in cells]
        amount_columns = [document_amount(cell) for cell in monetary_cells]
        has_value = any(amount is not None for amount in amount_columns)
        has_direct_values = DATES.search(label) is None
        account_ids = {cell.get("ACODE", "").split("|", 1)[0] for cell in monetary_cells} - {""}
        account_id = next(iter(account_ids)) if len(account_ids) == 1 else ""
        if len(account_ids) > 1:
            audit.reasons["conflicting_account_ids_in_source_row"] += 1
            continue
        metric = statement_metric(account_id, label, scope, sj, attribution=attribution,
                                  allow_operating_revenue=first_financial_line and has_value and has_direct_values,
                                  include_balance_totals=audit.include_balance_totals)
        if has_value and has_direct_values:
            first_financial_line = False
        audit.account("document", scope, sj, account_id, label, metric)
        if metric is None or (metric in COMPONENTS and not include_components):
            continue
        for start, end, positions in columns:
            selected = [cells[i] for i in positions if i in cells]
            values = [document_amount(cell) for cell in selected]
            for cell in selected:
                context = cell.get("ACODE", "").split("|")
                if len(context) > 3 and context[3] and context[3] != currency:
                    audit.reasons["currency_or_unit_unrecognized"] += 1
                    values = []
                    break
                contradictory_scope = "SeparateMember" if scope == "CFS" else "ConsolidatedMember"
                if len(context) > 1 and contradictory_scope in context[1]:
                    audit.reasons["document_scope_conflict"] += 1
                    values = []
                    break
            amounts = {value for value in values if value is not None}
            if len(amounts) > 1:
                audit.reasons["quarter_ytd_header_unrecognized"] += 1
            spacer_only = len(amounts) == 1 and all(
                value is not None or not cell_text(cell) for cell, value in zip(selected, values))
            if len(amounts) == 1 and (len(values) == 1 or spacer_only or all(value == values[0] for value in values)
                                     and len(set(selected)) == 1):
                value = amounts.pop()
                if metric == OPERATING:
                    value = signed_operating_amount(normalized, value)
                precision = Decimal(scale) * Decimal(10) ** min(value.as_tuple().exponent, 0)
                yield Fact(scope, metric, start, end, currency, value * scale, precision,
                           "document", f"{statement}:{label}", account_id, label, source_unit, statement)


def document_facts(path, receipt, report_end, *, diagnostics=None, include_components=False):
    audit = diagnostics if diagnostics is not None else ParserDiagnostics()
    with zipfile.ZipFile(path) as zipped:
        names = [n for n in zipped.namelist() if n.rsplit("/", 1)[-1] == f"{receipt}.xml"]
        if len(names) != 1:
            audit.reasons["document_receipt_mismatch"] += 1
            return []
        root = xml(zipped.read(names[0]), recover=True)
    return statement_sections(root, names[0], report_end, audit, include_components=include_components)


CFS_MENTION = re.compile(r"연결(?:재무|손익|포괄|대차|\(포괄\)|감사|영업|당기|기준)")
CFS_NOT_REQUIRED = re.compile(r"연결(?:재무제표|대상)[^.]{0,20}?(?:작성하지않|작성대상이아니|해당사항(?:은)?없|해당없|"
                              r"제출대상이아니|작성의무가없|종속(?:회사|기업)(?:가|이|은|는)?없)|종속(?:회사|기업)(?:가|이|은|는)?없")


def separate_only_document(root):
    """True when the filing itself says no consolidated statements exist, or never mentions any."""
    mentioned = False
    for node in root.iter("TITLE", "P", "TABLE", "SPAN"):
        text = compact(cell_text(node.xpath("./TR[1]/*[1]")[0] if node.tag == "TABLE" and node.xpath("./TR[1]/*[1]")
                                 else node))
        if node.tag in {"TITLE", "TABLE", "SPAN"} and len(text) > 90 or len(text) > 400:
            continue
        if CFS_NOT_REQUIRED.search(text):
            return True
        mentioned = mentioned or bool(CFS_MENTION.search(text)) and len(text) <= 90
    for group in root.iter("TABLE-GROUP"):
        if group.get("ACLASS", "").startswith(("{XBRL}CIS", "{XBRL}CBS", "{XBRL}CF1")):
            return False
    return not mentioned


def statement_sections(root, evidence_name, report_end, audit, *, include_components=False):
    facts = []
    if root is None:
        audit.reasons["xml_structure_unrecognized"] += 1
        return facts
    audit.separate_only_document = separate_only_document(root)
    for section in root.iter():
        if not isinstance(section.tag, str) or not re.fullmatch(r"SECTION(?:-\d+)?", section.tag):
            continue
        title = SECTION_NUMBER.sub("", compact(section.findtext("TITLE") or ""))
        match = SECTION_TITLE.fullmatch(title)
        legacy = title == "재무제표등"
        if not match and not legacy:
            continue
        section_scope = ("CFS" if "연결" in match.groups() else "OFS") if match else None
        facts.extend(section_facts(section, section_scope, legacy, evidence_name, report_end, audit, include_components))
    if not audit.scopes and not audit.cfs_absence_evidence:
        audit.reasons["xml_structure_unrecognized"] += 1
    return facts


def section_facts(section, section_scope, legacy, name, report_end, audit, include_components):
    # These DART wrappers are used for embedded filing tables. Notes and unrelated sections
    # are never recursively scanned as statements.
    path = "./P|./TITLE|./TABLE|./TABLE-GROUP/P|./TABLE-GROUP/TITLE|./TABLE-GROUP//TABLE|./SECTION-3/TABLE|./SECTION-3/P"
    if legacy:
        path += "|./INSERTION/LIBRARY/TABLE-GROUP//TABLE|./INSERTION/LIBRARY/TABLE"
    kind, scope, header = None, None, []
    for element in section.xpath(path):
        rows = table_rows(element) if element.tag == "TABLE" else []
        if element.tag == "TABLE" and (not rows or not len(rows[0])):
            continue
        first = cell_text(rows[0][0]) if rows else cell_text(element)
        text = SECTION_NUMBER.sub("", compact(first))
        if element.tag == "P" and re.fullmatch(
            r"[\[<(]?(?:원화환산(?:기준)?|원화기준|환산재무제표|참고용환산재무제표)[:\])>]?", text
        ):
            break
        if element.tag == "P" and element.getparent() is section and section_scope == "CFS":
            if re.fullmatch(r"해당사항(?:은)?없(?:습니다|음)?[.]?", text) or re.search(
                r"연결재무제표(?:를|는)?(?:작성하지않|작성대상이아니|해당사항없)", text
            ):
                audit.cfs_absence_evidence.add(text[:120])
        heading = TITLES.fullmatch(text)
        if heading:
            qualifier = heading[1] or heading[3]
            if heading[1] and heading[3] and heading[1] != heading[3]:
                kind = None
                continue
            scope = ("CFS" if qualifier == "연결" else "OFS") if qualifier else section_scope
            kind = heading[2]
            if (section_scope and scope != section_scope) or kind in {"자본변동표", "현금흐름표"}:
                kind = None
                continue
            header = [first]
        if not kind:
            continue
        if rows and any(fiscal_header(row) for row in rows[:6]):
            if scope is None and audit.separate_only_document:
                # A lone unlabelled statement in a filing without any consolidated statement is the separate one.
                scope = "OFS"
                audit.reasons["unlabelled_statement_accepted_as_separate"] += 1
            if scope is None:
                audit.reasons["document_scope_unverified"] += 1
            else:
                if heading:
                    header.extend(cell_text(row) for row in rows[:6] if len(row) == 1)
                facts = list(statement_facts(element, "\n".join(header), scope, kind, report_end,
                                            name, audit, include_components))
                audit.scopes.add(scope)
                yield from facts
            kind = None
            continue
        if rows and all(len(row) <= 2 for row in rows) and len(rows) <= 10:
            header.extend(cell_text(row) for row in rows if DATES.search(cell_text(row)) or statement_unit(cell_text(row)))
        elif not rows and (DATES.search(first) or statement_unit(first)):
            header.append(first)


def fiscal_header(row):
    """Distinguish a comparative amount header from a dated statement caption."""
    return len(row) > 1 and any(FISCAL_HEADING.match(compact(cell_text(cell))) for cell in list(row)[1:])


def resolve_facts(facts):
    """Keep unique facts and expose conflicting values at the exact source key."""
    groups = defaultdict(list)
    for fact in facts:
        groups[fact.key].append(fact)
    resolved, ambiguous = {}, set()
    for key, group in groups.items():
        if len({f.amount for f in group}) == 1:
            resolved[key] = min(group, key=lambda f: (f.precision_unit, f.reference))
        else:
            ambiguous.add(key)
    return resolved, ambiguous


def duration(fact, fiscal_quarter, fiscal_start):
    if fact.start is None:
        return "instant"
    if fact.start == fiscal_start:
        return "annual" if fiscal_quarter == 4 else "quarter_and_ytd" if fiscal_quarter == 1 else "ytd"
    if fiscal_quarter in {2, 3} and fact.start == (pd.Timestamp(fact.end) - pd.offsets.MonthBegin(3)).date():
        return "quarter"
    return "other_duration"
