"""Parse focused wire questions and format values supported by the graph."""
from decimal import Decimal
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


def parse_wire_request(question):
    question = normalize(question).translate(str.maketrans("–—‑−", "----")).rstrip("?!., ")
    if selected := SELECT_GRADE.fullmatch(question):
        return selected["grade"], None, False
    if (lookup := READ_COMPONENT.fullmatch(question)) is None:
        return None
    name = lookup["component"]
    symbol = name.title() if re.fullmatch(r"[a-z]{1,2}", name) else ELEMENT_LABELS.get(name)
    if not symbol or (lookup["symbol"] and lookup["symbol"].title() != symbol):
        return None
    return lookup["grade"], symbol, bool(lookup["there"] or lookup["reference"])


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
    components = [row for row in nodes
                  if len(row["trail"]) == compose_depth + 3
                  and row["trail"][compose_depth] == "Элементный состав"
                  and row["pointer"].startswith(pointer + "/")
                  and row["fields"].get("meta") == "Химический элемент"
                  and row["fields"].get("name") == symbol
                  and any(child.get("value") == "%" for child in row["children"])]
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


def format_component(report, symbol):
    bounds = component_bounds(report, symbol)
    lower = ("Числовой интервал", "Нижняя граница")
    upper = ("Числовой интервал", "Верхняя граница")

    def number(row):
        return format(Decimal(str(row["fields"]["value"])).normalize(), "f").replace(".", ",")

    def reference(row):
        return f"[{row['evidence_id']}]"

    if bounds.keys() == {lower, upper}:
        first, last = bounds[lower], bounds[upper]
        if first["fields"]["value"] <= last["fields"]["value"]:
            return f"{number(first)}–{number(last)}% {reference(first)} {reference(last)}"
    if len(bounds) == 1:
        (kind, row), = bounds.items()
        sign = {("Не более",): "≤ ", ("Не менее",): "≥ ", (): ""}.get(kind)
        if sign is not None:
            return f"{sign}{number(row)}% {reference(row)}"
    return None
