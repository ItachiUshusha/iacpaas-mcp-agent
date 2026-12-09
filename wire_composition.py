"""Parse focused wire questions and format values supported by the graph."""
from dataclasses import dataclass, replace
from decimal import Decimal
from difflib import get_close_matches
import re

from retrieval import normalize

WIRE_DATABASE = "База металлопроволочных материалов"
GRADE = r"[«\"]?(?P<grade>св-[а-яёa-z0-9]+(?:-[а-яёa-z0-9]+)*)[»\"]?"
SELECT_GRADE = re.compile(
    rf"(?:выбери|рассматриваем|дальше говорим о)\s+"
    rf"(?:(?:марку|марке|проволоку|проволоке)\s+)?{GRADE}"
)
READ_COMPONENT = re.compile(
    r"(?:а\s+)?(?:сколько|какое содержание|какова доля|какой диапазон|"
    r"покажи (?:диапазон|содержание|долю))\s+"
    r"(?P<there>там\s+)?(?P<component>[а-яёa-z]+)(?:\s+\((?P<symbol>[a-z]{1,2})\))?"
    r"(?:\s+указан[оа])?(?:\s+в элементном составе(?:\s+проволоки)?)?"
    rf"(?:\s+(?:в|у|для)\s+(?:(?:марки|марке|проволоки|проволоке)\s+)?{GRADE}"
    r"|\s+(?P<reference>там|в ней|(?:в|для|у)\s+(?:этой|найденной|выбранной)\s+марк[еи]))?"
    r"(?:[.!?]?\s+(?:прочитай (?:ее|её) элементный состав и\s+)?"
    r"(?:покажи|приведи|дай|укажи)\s+(?:обе границы и\s+)?"
    r"ссылк[уи](?:\s+на (?:запись|исходные записи|исходные значения|обе границы))?)?"
)
PRESENCE_COMPONENT = re.compile(
    rf"(?:(?:марка\s+)?{GRADE}\s*[,.:]?\s+)?"
    r"(?:а\s+)?(?:(?:есть|содержится)\s+ли|присутствует\s+ли)\s+"
    r"(?:(?:там|в ней|в этой марке|в выбранной марке)\s+)?"
    r"(?P<component>[а-яёa-z]+)(?:\s+(?:там|в ней|в этой марке|в выбранной марке))?"
)
ELEMENT_NAMES = {
    "алюмини": "Al", "берилли": "Be", "ванади": "V", "желез": "Fe",
    "кремни": "Si", "магни": "Mg", "марганц": "Mn", "марганец": "Mn",
    "мед": "Cu", "молибден": "Mo", "никел": "Ni", "ниоби": "Nb",
    "сер": "S", "титан": "Ti", "углерод": "C", "фосфор": "P",
    "хром": "Cr", "цери": "Ce", "цинк": "Zn", "циркони": "Zr", "азот": "N",
}
ELEMENT_LABELS = {
    stem + ending: symbol for stem, symbol in ELEMENT_NAMES.items()
    for ending in ("", "а", "я", "и", "ы", "й", "ь", "о")
}
SELECT_COMPONENT = re.compile(
    r"(?:выбери|подбери|возьми)\s+(?P<selection>любую|другую|одну)\s+"
    r"проволоку\s+и\s+"
    r"(?:напиши|укажи|покажи|скажи)\s+(?:содержание|долю)\s+"
    r"(?P<component>[а-яёa-z]+)(?:\s+в ней)?"
)

SCALE_VERBS = {
    "умножь": "multiply", "умножить": "multiply", "умножьте": "multiply",
    "раздели": "divide", "разделить": "divide", "разделите": "divide",
    "подели": "divide", "поделить": "divide", "поделите": "divide",
}
NUMBER_WORDS = {"два": "2", "две": "2", "двое": "2", "три": "3", "четыре": "4", "пять": "5", "десять": "10"}
FACTOR = r"[+-]?\d{1,8}(?:[.,]\d{1,8})?|" + "|".join(NUMBER_WORDS)
SCALE_REQUEST = re.compile(
    rf"(?P<verb>[а-яё]{{6,10}})(?:\s+(?P<after>.+?))?\s+н[ав]\s+(?P<factor>{FACTOR})"
)
DOUBLE_REQUEST = re.compile(r"(?:удвой(?:те)?|удвоить)(?:\s+(?P<after>.+))?")
CHANGE_BY_FACTOR = re.compile(
    rf"(?P<verb>увеличь|увеличить|уменьши|уменьшить)(?:\s+(?P<after>.+?))?\s+"
    rf"(?:(?:в\s+(?P<factor>{FACTOR})\s+раз(?:а)?)|(?P<twice>вдвое|втрое))"
)
SCALE_OBJECT = re.compile(
    rf"(?:(?:содержание|дол[яю]|процент)\s+)?(?:(?P<element>[а-яёa-z]+)\b\s*)?(?:"
    rf"(?:в|у|для)\s+(?:(?:марки|проволоки|проволоке)\s+)?{GRADE}"
    r"|в ней|там|в (?:этой|выбранной|текущей) марке)?"
)
SCALE_CUE = re.compile(
    rf"\b(?:умнож|уснож|удво|утро|половин)\w*"
    rf"|\b(?:увелич|уменьш)\w*[^.!?]*\s+(?:вдвое|втрое|в\s+(?:{FACTOR})\s+раз(?:а)?)\b"
    rf"|\b(?:раздел|подел)\w*[^.!?]*\s+н[ав]\s+(?:{FACTOR})(?=$|[\s,;])"
)
WIRE_GRADE = re.compile(r"\b" + GRADE + r"(?![\w-])")


def normalized_wire_text(text):
    return normalize(text).translate(str.maketrans("–—‑−", "----")).rstrip("?!., ")


def element_symbol(name):
    if name and re.fullmatch(r"[a-z]{1,2}", name):
        return name.title()
    return ELEMENT_LABELS.get(name)


def explicit_wire_grades(question):
    return list(dict.fromkeys(match["grade"] for match in WIRE_GRADE.finditer(normalized_wire_text(question))))


def needs_wire_scale(question):
    return SCALE_CUE.search(normalized_wire_text(question)) is not None


def explicit_wire_elements(question):
    text = WIRE_GRADE.sub("", normalized_wire_text(question))
    return {ELEMENT_LABELS[word] for word in re.findall(r"[а-яё]+", text) if word in ELEMENT_LABELS}


@dataclass(frozen=True)
class WireCalculation:
    operation: str
    factor: Decimal
    symbol: str | None = None
    grade: str | None = None


@dataclass(frozen=True)
class WireMeasurement:
    symbol: str
    values: tuple
    sign: str
    sources: tuple

    def display(self):
        values = "–".join(format(value.normalize(), "f").replace(".", ",") for value in self.values)
        return f"{self.sign}{values}%"

    def scale(self, calculation):
        factor = calculation.factor
        values = tuple(value / factor if calculation.operation == "divide" else value * factor
                       for value in self.values)
        if not factor:
            return replace(self, values=(Decimal(0),), sign="")
        if factor < 0:
            signs = {"≤ ": "≥ ", "≥ ": "≤ "}
            return replace(self, values=tuple(reversed(values)), sign=signs.get(self.sign, self.sign))
        return replace(self, values=values)


def parse_arithmetic(question):
    question = re.sub(r"^(?:(?:а\s+)?теперь|ещ[её] раз|пожалуйста)\s*,?\s+", "",
                      normalized_wire_text(question)).removesuffix(", пожалуйста")
    if not needs_wire_scale(question) and not re.search(rf"\s+н[ав]\s+(?:{FACTOR})$", question):
        return None
    # Find a single command and resolve its object on either side of the verb.
    for request in (DOUBLE_REQUEST, CHANGE_BY_FACTOR, SCALE_REQUEST):
        for start in (match.start() for match in re.finditer(r"\b[а-яё]+\b", question)):
            match = request.fullmatch(question, start)
            if match is None:
                continue
            before = re.sub(r"\b(?:нужно|надо|можно|следует)$", "", question[:start].strip()).strip(" ,")
            after = (match["after"] or "").strip(" ,")
            if before and after:
                continue
            target = before or after
            symbol, grade = None, None
            if target and target not in {"ответ", "результат", "это", "его", "её", "ее"}:
                obj = SCALE_OBJECT.fullmatch(target)
                if obj is None:
                    continue
                symbol = element_symbol(obj["element"])
                if obj["element"] and not symbol:
                    continue
                grade = obj["grade"]
            if request is DOUBLE_REQUEST:
                return WireCalculation("multiply", Decimal(2), symbol, grade)
            verb = match["verb"]
            if request is CHANGE_BY_FACTOR:
                operation = "multiply" if verb.startswith("увелич") else "divide"
                factor = match["factor"] or ("2" if match["twice"] == "вдвое" else "3")
                return WireCalculation(operation, Decimal(NUMBER_WORDS.get(factor, factor).replace(",", ".")),
                                       symbol, grade)
            operation = SCALE_VERBS.get(verb)
            if operation is None:
                # Accept an unambiguous close spelling only in an otherwise
                # recognized calculation with a numeric operand.
                matches = {SCALE_VERBS[near] for near in get_close_matches(verb, SCALE_VERBS, n=len(SCALE_VERBS), cutoff=0.84)}
                operation = matches.pop() if len(matches) == 1 else None
            if operation:
                factor = NUMBER_WORDS.get(match["factor"], match["factor"])
                return WireCalculation(operation, Decimal(factor.replace(",", ".")), symbol, grade)
    return None


def wire_record(source):
    trail = source.get("trail", [])
    resource = source.get("resource", {})
    if (not resource.get("path") or resource.get("title") != WIRE_DATABASE or len(trail) < 3
            or not isinstance(trail[2], str) or not trail[2] or trail[1] == "Результат поиска"):
        return None
    return resource["path"], trail[2]


def cited_wire_measurement(sources):
    """Extract one unambiguous measurement from cited numerical nodes."""
    element_rows = [row for row in sources if wire_record(row) and len(row["trail"]) >= 7
                    and row["trail"][3] == "Элементный состав"]
    entries = {(row.get("export_sha256"), tuple(row["trail"][:6])) for row in element_rows}
    if len(entries) != 1:
        return None
    bounds = {}
    for row in element_rows:
        fields = row["fields"]
        value = fields.get("value")
        if fields.get("meta") != "Числовое значение" or type(value) not in (int, float) or not 0 <= value <= 100:
            continue
        kind = tuple(row["trail"][6:-1])
        if kind in bounds:
            return None
        bounds[kind] = row
    return measurement_from_bounds(element_rows[0]["trail"][5], bounds)


def parse_wire_request(question):
    question = normalized_wire_text(question)
    if selected := SELECT_GRADE.fullmatch(question):
        return selected["grade"], None, False
    lookup = READ_COMPONENT.fullmatch(question) or PRESENCE_COMPONENT.fullmatch(question)
    if lookup is None:
        return None
    symbol = element_symbol(lookup["component"])
    groups = lookup.groupdict()
    supplied = groups.get("symbol")
    if not symbol or (supplied and supplied.title() != symbol):
        return None
    return lookup["grade"], symbol, bool(groups.get("there") or groups.get("reference")
                                         or lookup.re is PRESENCE_COMPONENT)


def parse_wire_component_selection(question):
    match = SELECT_COMPONENT.fullmatch(normalize(question).rstrip("?!., "))
    if match:
        symbol = element_symbol(match["component"])
        if symbol:
            return symbol, match["selection"] == "другую"
    return None


def is_component(row, symbol):
    fields = row["fields"]
    return (fields.get("meta") == "Химический элемент" and fields.get("name") == symbol
            and any(child.get("value") == "%" for child in row["children"]))


def exact_wire_grade(report, query):
    grade = normalize(query).strip('«»"')
    matches = [row for row in report["matches"]
               if len(row["trail"]) == 3 and normalize(row["fields"].get("name", "")) == grade]
    if len(matches) == 1 and not report["matches_truncated"]:
        return matches[0]
    return None


def component_bounds(report, symbol):
    """Return the bounds and their witnesses for one percentage entry."""
    nodes = report["descendants"]
    selected = report["selected"]
    pointer = selected["pointer"]
    compose_depth = len(selected["trail"])
    if is_component(selected, symbol):
        components = [selected]
    else:
        components = [row for row in nodes
                      if len(row["trail"]) == compose_depth + 3
                      and row["trail"][compose_depth] == "Элементный состав"
                      and row["pointer"].startswith(pointer + "/")
                      and is_component(row, symbol)]
    if len(components) != 1:
        return {}
    anchor = components[0]
    bounds = {}
    for row in nodes:
        if not row["pointer"].startswith(anchor["pointer"] + "/"):
            continue
        fields = row["fields"]
        value = fields.get("value")
        if fields.get("meta") != "Числовое значение" or type(value) not in (int, float) or not 0 <= value <= 100:
            continue
        kind = tuple(row["trail"][len(anchor["trail"]):-1])
        if kind in (("Числовой интервал", "Нижняя граница"), ("Числовой интервал", "Верхняя граница"),
                    ("Не более",), ("Не менее",), ()):
            if kind in bounds:
                return {}
            bounds[kind] = row
    return bounds


def measurement_from_bounds(symbol, bounds):
    lower = ("Числовой интервал", "Нижняя граница")
    upper = ("Числовой интервал", "Верхняя граница")

    def number(row):
        return Decimal(str(row["fields"]["value"]))

    if bounds.keys() == {lower, upper}:
        first, last = bounds[lower], bounds[upper]
        if first["fields"]["value"] <= last["fields"]["value"]:
            return WireMeasurement(symbol, (number(first), number(last)), "", (first, last))
    if len(bounds) == 1:
        (kind, row), = bounds.items()
        sign = {("Не более",): "≤ ", ("Не менее",): "≥ ", (): ""}.get(kind)
        if sign is not None:
            return WireMeasurement(symbol, (number(row),), sign, (row,))
    return None


def read_component(report, symbol):
    return measurement_from_bounds(symbol, component_bounds(report, symbol))


def format_component(measure):
    references = " ".join(f"[{row['evidence_id']}]" for row in measure.sources)
    return f"{measure.display()} {references}"
