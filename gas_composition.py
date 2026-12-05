"""Read the component and percentage structures of the IACPaaS gas ontology."""
from decimal import Decimal, InvalidOperation
import re

from domain import CommonGasImpurity, Fault, GasClassReport, GasCompositionReport, GasRecord, GasShare
from retrieval import bounded, evidence, index_export, label, normalize

# Common user spellings that do not share a stem with the ontology class name.
GAS_ALIASES = {
    "co2": "двуокиси углерода", "co₂": "двуокиси углерода",
    "углекислый газ": "двуокиси углерода", "углекислого газа": "двуокиси углерода",
    "двуокись углерода": "двуокиси углерода", "диоксид углерода": "двуокиси углерода",
    "n2": "азота", "o2": "кислорода", "h2": "водорода", "ch4": "метана",
    "c2h2": "ацетилена", "ar": "аргона", "he": "гелия", "ne": "неона",
    "kr": "криптона", "xe": "ксенона",
}
# Word stems a user may write for each ontology class. Detection is by prefix so
# «аргон», «аргона», «аргоновых» all resolve to the same class.
BASE_FORMS = (
    ("аргон", "аргона"), ("гели", "гелия"), ("водород", "водорода"),
    ("азот", "азота"), ("кислород", "кислорода"), ("метан", "метана"),
    ("неон", "неона"), ("ацетилен", "ацетилена"), ("криптон", "криптона"),
    ("ксенон", "ксенона"), ("углекисл", "двуокиси углерода"),
    ("двуокис", "двуокиси углерода"), ("диоксид", "двуокиси углерода"),
    ("пропан", "пропана и бутана"), ("бутан", "пропана и бутана"),
)


# Ontology base -> the component symbol used in «Объемные доли компонентов».
COMPONENT_SYMBOLS = {
    "аргона": "Ar", "гелия": "He", "водорода": "H", "азота": "N", "кислорода": "O",
    "метана": "CH₄", "неона": "Ne", "криптона": "Kr", "ксенона": "Xe",
    "ацетилена": "C₂H₂", "двуокиси углерода": "CO₂",
}
# Symbol -> the Russian name a user recognises, for answer text only.
COMPONENT_DISPLAY = {
    "O": "кислород", "N": "азот", "H": "водород", "C": "углерод", "Ar": "аргон",
    "He": "гелий", "Ne": "неон", "Kr": "криптон", "Xe": "ксенон",
    "CH₄": "метан", "CO₂": "двуокись углерода", "CO": "угарный газ",
    "C₂H₂": "ацетилен", "Водяные пары": "водяные пары",
}
COMPONENT_ALIASES = {
    "o": "O", "n": "N", "h": "H", "c": "C", "ar": "Ar", "he": "He", "ne": "Ne",
    "kr": "Kr", "xe": "Xe", "co2": "CO₂", "ch4": "CH₄", "co": "CO",
    "углерода": "C", "углерод": "C", "водяные пары": "Водяные пары", "вода": "Водяные пары",
}


def component_display(symbol):
    """Russian name of a component symbol, falling back to the symbol itself."""
    return COMPONENT_DISPLAY.get(symbol, symbol)


def component_symbol(text):
    """Map an impurity name or formula to the symbol used inside a gas record."""
    value = normalize(text).strip()
    if not value:
        return None
    if value in COMPONENT_ALIASES:
        return COMPONENT_ALIASES[value]
    base = token_base(re.sub(r"[^a-zа-яё0-9]+", "", value))
    return COMPONENT_SYMBOLS.get(base) if base else None


def same_component(left, right):
    """Symbols compare exactly; long Russian words compare by stem."""
    a, b = normalize(left), normalize(right)
    if a == b:
        return True
    return len(b) >= 4 and len(a) >= 4 and stem(a) == stem(b)


def token_base(token):
    """Map one normalized token to the ontology base it names, if any."""
    for prefix, canonical in BASE_FORMS:
        if token.startswith(prefix):
            return canonical
    return GAS_ALIASES.get(token)


def detect_bases(text):
    """Class names named in a question, in the order they appear, without duplicates."""
    found = []
    for token in re.findall(r"[a-zа-яё0-9]+", normalize(text)):
        base = token_base(token)
        if base and base not in found:
            found.append(base)
    return found


def plain_composition_question(text, base):
    """True when the request is about the class as a whole, not one grade or a mix.

    «Какие примеси имеет аргон?», «Из чего состоит аргон?» are class-level requests
    we can answer in code. A grade («… в марке 6.0»), a share of a mixture, or a
    quantity question needs a specific record, so the model-driven path keeps it.
    """
    tokens = re.findall(r"[a-zа-яё0-9]+", normalize(text))
    if not any(token_base(token) == base for token in tokens):
        return False
    if any(character.isdigit() for character in text):
        return False
    return not any(marker in normalize(text) for marker in
                   ("марк", "сорт", "класс", "смес", "количеств", "сколько грамм"))

ENDINGS = ("ами", "ями", "ов", "ев", "ой", "ей", "ом", "ем", "ах", "ях",
           "ам", "ям",
           "а", "я", "ы", "и", "у", "ю", "е", "й")


def stem(word):
    """Crude Russian stem so «гелий» matches the ontology class «Гелия».

    A one-letter ending may be removed down to three letters, so short nouns
    that differ only in case («база» / «базы») share a stem. Longer endings keep
    the stricter four-letter floor to avoid trimming real roots.
    """
    value = normalize(word)
    for ending in ENDINGS:
        floor = 4 if len(ending) >= 3 else 3
        if value.endswith(ending) and len(value) - len(ending) >= floor:
            return value[:-len(ending)]
    return value


def class_name(pointer, rows):
    return normalize(label(rows[pointer][0])).removeprefix("газы на основе ")


def analyze_gas_export(resource, raw, base, compare_with, limit):
    rows, digest = index_export(raw)

    def children(pointer):
        return [f"{pointer}/successors/{i}" for i, _ in enumerate(rows[pointer][0].get("successors", []))]

    def by_meta(pointer, *names):
        return [p for p in children(pointer) if rows[p][0].get("meta") in names]

    def ref(pointer):
        return evidence(rows, pointer, digest, child_limit=3)

    def designation(pointer):
        symbols = by_meta(pointer, "Химическое обозначение")
        return label(rows[symbols[0]][0]) if len(symbols) == 1 else None

    def shares_for(record):
        shares = []
        sections = by_meta(record, "Объемные доли компонентов", "Объёмные доли компонентов")
        for section in sections:
            for entry in by_meta(section, "Компонент"):
                for component in children(entry):
                    symbol = label(rows[component][0])
                    grouped = rows[component][0].get("meta") == "Совокупность химических веществ"
                    components = ([label(rows[p][0]) for p in by_meta(component, "Химическое обозначение")]
                                  if grouped else [symbol])
                    containers = by_meta(component, "Содержание") if grouped else [component]
                    for container in containers:
                        units = by_meta(container, "%")
                        if len(units) != 1 or rows[units[0]][0].get("value") != "%" or not components:
                            continue
                        bounds = {"Не менее": "≥", "Не более": "≤"}
                        values = [(p, bounds[rows[b][0]["meta"]]) for b in by_meta(container, *bounds)
                                  for p in by_meta(b, "Числовое значение")]
                        values.extend((p, "=") for p in by_meta(container, "Числовое значение"))
                        for pointer, relation in values:
                            value = rows[pointer][0].get("value")
                            if type(value) in (int, float) and 0 <= value <= 100:
                                shares.append(GasShare(components=components, relation=relation,
                                                       percent=format(Decimal(str(value)).normalize(), "f"),
                                                       evidence=ref(pointer)))
        return shares

    groups = [p for p, (node, _) in rows.items() if node.get("meta") == "Класс газов"]

    def analyze_group(query):
        needle = normalize(query)
        if not needle:
            raise Fault("INVALID_ARGUMENT", "Нужно название класса или обозначение основного газа.",
                        "Например: Газы на основе Аргона или Ar.")
        # One spelling table for both free text and exact class names.
        detected = detect_bases(needle)
        if len(detected) == 1:
            needle = detected[0]
        else:
            needle = GAS_ALIASES.get(needle, needle)

        def matches(pointer):
            name = normalize(label(rows[pointer][0])).removeprefix("газы на основе ")
            if needle in {normalize(label(rows[pointer][0])), name}:
                return True
            if len(needle) >= 3 and name.startswith(needle):
                return True
            # «Гелий» и «Гелия» one stem; exact case forms are not enough.
            if len(needle) >= 4 and stem(name) == stem(needle):
                return True
            return any(needle == normalize(symbol) or (len(needle) >= 3 and stem(needle) == stem(symbol))
                       for record in by_meta(pointer, "Газ")
                       if (symbol := designation(record)))

        candidates = [p for p in groups if matches(p)]
        if len(candidates) != 1:
            raise Fault("GAS_CLASS_NOT_FOUND", "Не найден единственный подходящий класс газов.",
                        "Выберите точное название класса из search_inforesource.")
        group = candidates[0]
        records = []
        impurities = {}
        for record in by_meta(group, "Газ"):
            symbol = designation(record)
            shares = shares_for(record)
            if symbol is None or not shares:
                continue
            for share in shares:
                if share.relation == "≤":
                    for component in share.components:
                        if normalize(component) != normalize(symbol):
                            impurities.setdefault(normalize(component), (component, share.evidence))
            main = [Decimal(share.percent) for share in shares
                    if share.components == [symbol] and share.relation in {"=", "≥"}]
            if len(main) == 1:
                records.append((main[0], GasRecord(record=ref(record), base=symbol, shares=shares)))
        total = len(by_meta(group, "Газ"))
        records.sort(key=lambda pair: (pair[0].copy_negate(), normalize(pair[1].record.trail[-1]), pair[1].record.pointer))
        return GasClassReport(group=ref(group), matched_records=len(records), unranked_records=total-len(records),
                              records=[record for _, record in records[:limit]]), impurities

    if normalize(base) in {"*", "все", "все газы", "любой"}:
        # Reverse question: which classes list every component named in
        # compare_with. One export is already in memory, so all classes are
        # scanned here instead of re-exporting once per class. Only the matching
        # shares are returned, so the answer stays bounded.
        # A leading «!» asks for the complement: classes where the emergency is
        # not documented. Non-matching classes are then returned with 0 records.
        exclude = compare_with.strip().startswith("!")
        if exclude:
            compare_with = compare_with.strip()[1:]
        wanted = [component_symbol(part) or part for part in compare_with.split(",") if part.strip()]
        if not wanted:
            # No impurity: return per-class totals and the best-record witness of
            # each class, so "how many grades" and "which gas is the cleanest" need
            # one export instead of one call per class.
            totals = []
            for pointer in sorted(groups, key=lambda p: normalize(label(rows[p][0]))):
                records = by_meta(pointer, "Газ")
                matched = 0
                unranked = 0
                best = None
                best_value = None
                for record in records:
                    shares = shares_for(record)
                    if not shares:
                        unranked += 1
                        continue
                    matched += 1
                    symbol = designation(record)
                    main = [share for share in shares
                            if symbol and share.components == [symbol] and share.relation in {"=", "≥"}]
                    try:
                        value = Decimal(main[0].percent) if main else None
                    except (InvalidOperation, AttributeError):
                        value = None
                    if value is not None and (best_value is None or value > best_value):
                        best_value = value
                        best = GasRecord(record=ref(record), base=symbol, shares=shares)
                totals.append(GasClassReport(group=ref(pointer), matched_records=matched,
                                             unranked_records=unranked,
                                             records=[best] if best else []))
            return bounded(GasCompositionReport(resource=resource, export_sha256=digest, groups=totals,
                                                common_impurities=[]))
        reports = []
        for pointer in sorted(groups, key=lambda p: normalize(label(rows[p][0]))):
            records = by_meta(pointer, "Газ")
            bases = {designation(record) for record in records}
            bases = {base for base in bases if base}
            if len(bases) == 1 and any(same_component(next(iter(bases)), needle)
                                       for needle in wanted):
                # A class cannot have its own main gas as an impurity.
                continue
            matched, witness = 0, None
            for record in records:
                shares = shares_for(record)
                hits = []
                for needle in wanted:
                    share = next((share for share in shares
                                  if any(same_component(component, needle)
                                         for component in share.components)), None)
                    if share is None:
                        break
                    hits.append(share)
                else:
                    if hits:
                        matched += 1
                        if witness is None:
                            witness = GasRecord(record=ref(record), base=designation(record), shares=hits)
            if matched or (exclude and records):
                reports.append(GasClassReport(group=ref(pointer), matched_records=matched,
                                              unranked_records=0,
                                              records=[witness] if witness else []))
        return bounded(GasCompositionReport(resource=resource, export_sha256=digest, groups=reports,
                                            common_impurities=[]))

    first, left = analyze_group(base)
    results = [first]
    common = []
    if compare_with:
        second, right = analyze_group(compare_with)
        if first.group.pointer == second.group.pointer:
            raise Fault("INVALID_ARGUMENT", "Для сравнения нужны два разных класса.", "Укажите другой класс газа.")
        if not left or not right:
            raise Fault("INSUFFICIENT_DATA", "Для сравнения нужны записи примесей в обоих классах.",
                        "Откройте составы марок в источнике и проверьте полноту экспорта.")
        # Only the summary and witnesses are needed for comparison.
        first.records = []
        second.records = []
        results.append(second)
        common = [CommonGasImpurity(component=left[key][0], left=left[key][1], right=right[key][1])
                  for key in sorted(left.keys() & right.keys())]
    return bounded(GasCompositionReport(resource=resource, export_sha256=digest, groups=results,
                                        common_impurities=common))
