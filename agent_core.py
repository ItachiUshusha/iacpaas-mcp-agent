"""Small bounded function-calling runtime, independent of provider and MCP transport."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
from uuid import uuid4

import jsonschema

from answer_evidence import collect_evidence, audit_answer, revalidate_evidence
from domain import Fault, validate_concept_start
from retrieval import normalize
from gas_composition import (component_display, component_symbol, detect_bases,
                            plain_composition_question, stem, token_base)
from wire_composition import (WIRE_DATABASE, WireCalculation, cited_wire_measurement, exact_wire_grade,
                              explicit_wire_elements, explicit_wire_grades, format_component, is_component,
                              needs_wire_scale, parse_arithmetic, parse_wire_component_selection,
                              parse_wire_request, read_component, wire_record)

READ_TOOLS = {"list_inforesources", "get_inforesource", "get_subgraph", "count_graph"}
SEARCH_TOOLS = {"search_inforesource", "compare_node_children", "rank_records_by_percentage",
                "search_fund_content", "analyze_gas_composition", "read_export_node"}
DISCOVERY_TOOLS = {"list_inforesources", "list_fund_resources", "search_fund_content"}
READ_ONLY_TOOLS = READ_TOOLS | SEARCH_TOOLS | DISCOVERY_TOOLS
WRITE_TOOLS = {"create_folder", "delete_folder"}
ALLOWED_TOOLS = READ_ONLY_TOOLS | WRITE_TOOLS
COMPOSITION_QUERY = re.compile(r"(?:примес|состав|состо|содерж|компонент|входя|входит|веществ|процент|доля|долю|чистот|на основе)", re.IGNORECASE)
IMPURITY_QUERY = re.compile(r"(?:примес)", re.IGNORECASE)
# Intersection of two classes: the user asks what they have in common.
COMPARISON_QUERY = re.compile(r"(?:сравн|общ\w*\s+примес|что\s+общего|одинаков\w*)",
                              re.IGNORECASE)
# Side-by-side description of two classes: the user asks how they differ.
DIFFERENCE_QUERY = re.compile(r"(?:отлича\w*|разниц\w*|различ\w*|в\s+ч[её]м\s+разниц)",
                              re.IGNORECASE)
RANKING_QUERY = re.compile(r"(?:отсортир|сортир|упорядоч|рейтинг|самы\w*\s+(?:чист|богат)|"
                           r"ранжир|по\s+(?:возрастанию|убыванию))", re.IGNORECASE)
GRADES_LIST_QUERY = re.compile(r"(?:марк|сорт|марок|сортов)", re.IGNORECASE)
GASES_WITH_IMPURITY = re.compile(
    r"(?:как\w*\s+газ\w*|газ\w*\s*(?:,?\s*(?:в\s+котор\w*|где))?\s*"
    r"(?:содерж|име|есть|вход|в котор|где|с\s+примес))",
    re.IGNORECASE)
GAS_QUERY = re.compile(r"(?:газ|аргон|водород|гели|азот|кислород|метан|неон|ксенон|криптон|ацетилен|пропан|бутан|углекисл|двуокис|диоксид)", re.IGNORECASE)
GAS_DATABASE = "База технологических газов"
# A listing of the authenticated fund. It must name «фонд» explicitly so that
# «какие базы данных доступны» stays a local-catalog question.
FUND_LIST_QUERY = re.compile(
    r"(?i)^(?:(?:покажи|перечисли|выведи|дай|какие|что)\s+)?"
    r"(?:у\s+меня\s+)?(?:есть\s+)?(?:мои\s+)?"
    r"(?:(?:базы(?:\s+данных)?|ресурсы|список\s+(?:баз|ресурсов)|данные)\b"
    r"[^.!?]{0,40}?\bфонд\w*"
    r"|(?:в|из)\s+(?:мо[её]м\s+)?фонд\w*)"
    r"[?!.]*$"
)
GAS_COMPARISON_QUERY = re.compile(
    r"(?:какие\s+)?общие\s+примеси\s+(?:(?:указаны|есть)\s+)?у\s+газов\s+на\s+основе\s+"
    r"(?P<base>[^\W\d_]+)\s+и\s+(?P<other>[^\W\d_]+)[?.]?"
    r"(?:\s+покажи\s+исходные\s+записи\s+с\s+обеих\s+сторон[.!]?)?",
    re.IGNORECASE,
)


def gas_comparison_question(text):
    """Return two gas classes for a free-form «сравни примеси X и Y» request.

    The strict GAS_COMPARISON_QUERY covers one exact wording; users naturally write
    «Сравни примеси аргона и гелия» or «Общие примеси гелия и метана». Both map to
    the same deterministic analyze_gas_composition(compare_with=…) call.
    """
    if MUTATION_COMMAND.search(text) or CONTINUATION.search(text) or OUTPUT_CHANGE.search(text):
        return None
    if not COMPARISON_QUERY.search(text):
        return None
    bases = detect_bases(text)
    if len(bases) != 2:
        return None
    rest = text.casefold()
    for marker in ("марк", "сорт", "класс", "%", "процент", "дол", "чистот"):
        if marker in rest:
            return None
    return bases[0], bases[1]


def gas_grade_question(text):
    """Return (class, grade) for «… марка 6,0» / «… высший сорт» questions.

    These are answerable from the same class export: find the record whose name
    contains the requested grade. Keeping it in code makes the common «какой
    процент аргона в марке 6.0» deterministic and immune to tool-choice drift.
    """
    if MUTATION_COMMAND.search(text) or CONTINUATION.search(text) or OUTPUT_CHANGE.search(text):
        return None
    bases = detect_bases(text)
    if len(bases) != 1:
        return None
    value = text.casefold()
    grade = None
    numbered = re.findall(r"марк\w*\s*([0-9]+(?:[.,][0-9]+)?)", value)
    decimals = re.findall(r"[0-9]+[.,][0-9]+", value)
    if len(numbered) > 1 or len(decimals) > 1:
        # Two grades are a comparison, not a single record: leave it to the model.
        return None
    if numbered:
        grade = numbered[0].replace(",", ".")
    else:
        # «какой процент Ar в 5.5?» names the grade without the word «марка».
        bare = re.search(r"\bв\s+([0-9]+[.,][0-9]+)\b", value)
        if bare and re.search(r"(?i)процент|дол|чист", value):
            grade = bare.group(1).replace(",", ".")
        elif decimals and "%" not in value and not any(
                marker in value for marker in ("смес", "количеств", "процент", "дол", "чист")):
            # «Аргон 4.8» names the grade by its bare number.
            grade = decimals[0].replace(",", ".")
        else:
            for phrase in ("высший сорт", "первый сорт", "второй сорт", "высокой чистоты",
                           "технический", "медицинск", "пищев"):
                if phrase in value:
                    grade = phrase
                    break
    if not grade:
        return None
    return bases[0], grade


def gas_grade_pair_question(text):
    """Return (class, grade_a, grade_b, mode) for «марки аргона 6.0 и 4.8».

    Two numeric grades of one class are a comparison of two records inside a
    single class export. Neither a mixture share nor a purity threshold belongs
    here: those carry «%», «смесь», «не менее» and similar markers.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    if "%" in text or re.search(r"(?i)смес", text):
        return None
    if re.search(r"(?i)не\s+(?:менее|более|ниже|выше)|свыше|более|менее", text):
        return None
    bases = detect_bases(text)
    if len(bases) != 1:
        return None
    grades = re.findall(r"(?<![\d.,])(\d[.,]\d)(?![\d])", normalize(text))
    if len(grades) != 2 or grades[0] == grades[1]:
        return None
    if not (COMPARISON_QUERY.search(text) or DIFFERENCE_QUERY.search(text)
            or re.search(r"(?i)марк|сорт|чищ|чист", text)):
        return None
    # «Чем отличаются» asks for the diff, «что общего» for the intersection,
    # «6.0 или 5.5 чище?» for the higher main-gas share, and a plain «сравни
    # марки» deserves the full side-by-side table.
    if re.search(r"(?i)чищ|чист", text):
        mode = "cleanest"
    elif DIFFERENCE_QUERY.search(text):
        mode = "difference"
    elif re.search(r"(?i)что\s+общего|общ\w*\s+(?:компонент|примес)|одинаков", text):
        mode = "common"
    else:
        mode = "both"
    return (bases[0], grades[0].replace(",", "."), grades[1].replace(",", "."), mode)


def gas_pair_question(text):
    """Return two gas classes for a plain «примеси аргона и гелия» request.

    Without a comparison word the user wants both classes described, not only the
    components they share. «Какие газы содержат примеси …» is a different task and
    still goes to the model: it asks which records mention both impurities.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    if COMPARISON_QUERY.search(text) or GASES_WITH_IMPURITY.search(text):
        return None
    # «Содержит ли аргон кислород?» asks about one impurity inside one class,
    # not for a description of two classes. That is a component filter.
    if re.search(r"(?i)(?:есть|содерж\w*|име\w*|присутств\w*)\s+ли\b", text):
        return None
    if not (COMPOSITION_QUERY.search(text) or IMPURITY_QUERY.search(text)
            or DIFFERENCE_QUERY.search(text)):
        return None
    if re.search(r"[0-9]", text):
        return None
    bases = detect_bases(text)
    if len(bases) != 2:
        return None
    if any(marker in text.casefold() for marker in ("марк", "сорт", "класс", "%", "процент", "дол", "чистот")):
        return None
    return bases[0], bases[1]


COMPONENT_NAMES = (
    ("кислород", "O"), ("азот", "N"), ("водород", "H"), ("углерод", "C"),
    ("метан", "CH₄"), ("двуокись углерода", "CO₂"), ("диоксид углерода", "CO₂"),
    ("углекислый газ", "CO₂"), ("co2", "CO₂"), ("угарный газ", "CO"),
    ("водяные пары", "Водяные пары"), ("вода", "Водяные пары"),
    ("неон", "Ne"), ("аргон", "Ar"), ("гелий", "He"), ("криптон", "Kr"),
    ("ксенон", "Xe"), ("ацетилен", "C₂H₂"),
)
THRESHOLD_QUERY = re.compile(
    r"(?i)(?:чист|чищ|содержан|дол)\w*[^0-9]{0,25}?"
    r"(?P<relation>не\s+менее|не\s+более|не\s+ниже|не\s+выше|от|свыше|более|менее|>=|<=|≥|≤)?"
    r"\s*(?P<value>\d+(?:[.,]\d+)?)\s*(?:%|процент\w*)?"
)
COMPONENT_FILTER_QUERY = re.compile(
    r"(?i)(?:марк|сорт|запис)\w*.*?(?:содерж\w*|примес\w*|есть|включа\w*|входит)"
)


def gas_component_filter(text):
    """Return (class, component symbol) for «марки аргона содержат кислород».

    Both the class and the impurity are gas names, so order decides: the first gas
    is the class, a later one is the filtered component. The class export already
    lists every share, so this is an in-memory selection with no model choice.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    value = normalize(text)
    order = []
    for token in re.findall(r"[a-zа-яё0-9]+", value):
        base = token_base(token)
        if base and base not in order:
            order.append(base)
    if len(order) != 2:
        return None
    # A pair question names two classes, not a class plus an impurity. Require a
    # listing word or an explicit "with" and reject conjunctions/comparisons.
    if COMPARISON_QUERY.search(text) or re.search(r"\sи\s", value) or "общ" in value:
        return None
    presence = re.search(r"(?i)(?:есть\s+ли|содержит\s+ли|имеется\s+ли|присутству\w*\s+ли)\b", text)
    if not (COMPONENT_FILTER_QUERY.search(text) or presence
            or re.search(r"(?i)(?:марк|сорт|запис)\w*|на\s+основе", text)):
        return None
    wanted = order[1]
    symbol = next((symbol for phrase, symbol in COMPONENT_NAMES
                   if token_base(phrase) == wanted
                   or re.search(rf"(?<![a-zа-яё]){re.escape(normalize(phrase))}(?![a-zа-яё])", value)), None)
    return (order[0], symbol) if symbol else None


def gas_threshold_question(text):
    """Return (class, relation, value) for «марки аргона с чистотой не менее X%».

    A single named grade is a different question: gas_grade_question answers it.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    match = THRESHOLD_QUERY.search(text)
    if not match:
        return None
    if gas_grade_question(text):
        # A named grade is a single-record question handled by gas_grade_question.
        return None
    # Two decimal numbers are two grades («6.0 или 5.5 чище?»), not a threshold.
    if len(re.findall(r"(?<![\d.,])\d[.,]\d(?![\d])", normalize(text))) > 1:
        return None
    # «Аргон 6.0 или 5.5 чище?» has no percent sign; a bare grade number is not a
    # purity threshold. Require a percent/word or an explicit relation.
    if not match.group("relation") and "%" not in text and not re.search(r"(?i)процент", text):
        return None
    bases = detect_bases(text)
    if len(bases) != 1:
        return None
    try:
        value = Decimal(match.group("value").replace(",", "."))
    except (InvalidOperation, AttributeError):
        return None
    if not Decimal(0) < value <= Decimal(100):
        return None
    phrase = (match.group("relation") or "").casefold()
    relation = "≤" if any(word in phrase for word in ("более", "выше", "<=", "≤")) else "≥"
    return bases[0], relation, value


def gases_with_impurities_question(text):
    """Return impurity symbols for «какие газы содержат примеси X и Y».

    Here every gas name is an impurity: the subject is «газы» as a whole. A
    «газы на основе аргона» subject is removed so the class is not read as an
    impurity of itself.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    if not GASES_WITH_IMPURITY.search(text):
        return None
    if CLEANEST_QUERY.search(text):
        # «Какой газ чище — аргон или гелий?» is a purity maximum, not a scan
        # for a named impurity.
        return None
    value = normalize(text)
    exclude = bool(re.search(
        r"(?i)(?:не\s+(?:содерж|име|вход)|без\s+(?:примес|примеси|содерж)|"
        r"не\s+в котор\w*|отсутству\w*)", value))
    if re.search(r"на\s+основе\s+[a-zа-яё0-9]+", value):
        # «Какие газы на основе аргона содержат гелий» is scoped to one class, so
        # it is a class filter, not a scan of every class.
        return None
    wanted = []
    for token in re.findall(r"[a-zа-яё0-9]+", value):
        base = token_base(token)
        symbol = component_symbol(base) if base else None
        if symbol and symbol not in wanted:
            wanted.append(symbol)
    for phrase, symbol in COMPONENT_NAMES:
        if symbol in wanted:
            continue
        if re.search(rf"(?<![a-zа-яё]){re.escape(normalize(phrase))}(?![a-zа-яё])", value):
            wanted.append(symbol)
    return (wanted, exclude) if wanted else None


CLEANEST_QUERY = re.compile(
    r"(?i)(?:"
    r"сам\w*\s+(?:чист\w*|богат\w*)"
    r"|чище\s+всех"
    r"|(?:как\w*|что|кто|какая|какой|покажи|назови)\b[^?]{0,40}?\bчищ\w*"
    r"|чищ\w*\s+(?:газ|марк|сорт|запис)"
    # «Аргон или гелий чище?» / «аргон и гелий — что чище?»
    r"|\bили\b[^?]{0,30}?\bчищ\w*"
    # The same maximum, worded without «чистый».
    r"|сам\w*\s+высок\w*\s+чист\w*"
    r"|наибольш\w*\s+дол\w*\s+основн"
    r"|меньше\s+всего\s+примес"
    r"|наименьш\w*\s+(?:числ\w*\s+)?примес"
    r"|с\s+наименьш\w*\s+примес"
    r")"
)
CLEANER_THAN_QUERY = re.compile(
    r"(?i)(?:есть\s+ли\s+)?(?:газ\w*|марк\w*|сорт\w*)?\s*чище\s+"
    r"(?P<base>[а-яё]+)"
)


DIRTIEST_QUERY = re.compile(
    r"(?i)(?:сам\w*\s+грязн\w*|грязн\w*\s+(?:газ|марк|сорт)|"
    r"(?:как\w*|что|кто)\b[^?]{0,40}?\bгрязн\w*)"
)


def gas_dirtiest_question(text):
    """Return classes for «какой газ самый грязный».

    This can only mean the lowest declared lower bound of the main gas. It is
    not a claim that the gas is dirty: the lower bound is a floor, and records
    without a numeric share are excluded.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    if re.search(r"[0-9]", text):
        return None
    if not DIRTIEST_QUERY.search(text):
        return None
    return detect_bases(text)


def gas_cleaner_than_question(text):
    """Return the gas name for «Есть ли газы чище гелия?».

    This is not a restriction to that class: the answer must scan every class
    and then say whether anything beats the named gas. Restricting the scan to
    the named class would just compare it with itself.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    if re.search(r"[0-9]", text):
        return None
    match = CLEANER_THAN_QUERY.search(text)
    if not match:
        return None
    base = token_base(match.group("base"))
    return base


def gas_cleanest_question(text):
    """Return the classes to compare for «какой газ самый чистый».

    The question is a maximum of the declared lower bound, so it needs every
    class. A pair («аргон или гелий чище?») limits the comparison to those two.
    A numeric purity filter («чище 99.9999%») is a different question and keeps
    the threshold path.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    if not CLEANEST_QUERY.search(text):
        return None
    if re.search(r"[0-9]", text):
        return None
    if detect_bases(text) and not re.search(r"(?i)чист|чищ|богат", text):
        return None
    return detect_bases(text)


INSIDE_RESOURCE_QUERY = re.compile(
    r"(?i)^(?:найди|поищи|покажи|найти)\s+(?:в|во|внутри)\s+(?P<rest>.+?)[?!.]*$"
)
INSIDE_DELIMITER = re.compile(
    r"(?i)\s+(?:слово|слова|текст|запис\w*|термин|значени\w*|про)\s+"
)


def inside_resource_question(text):
    """Return (resource phrase, search term) for «найди в Базе … аргон».

    Two phrasings are supported: an explicit delimiter («слово аргон», «про
    медь») and a bare trailing term («… газов аргон»). The bare form takes the
    last word as the term, so «найди в фонде ресурс про медь» is rejected.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    match = INSIDE_RESOURCE_QUERY.match(text.strip())
    if not match:
        return None
    rest = " ".join(match.group("rest").split())
    if re.search(r"(?i)\bфонд\w*|\bкаталог\w*", rest):
        return None
    delimiter = INSIDE_DELIMITER.search(rest)
    if delimiter:
        target, needle = rest[:delimiter.start()].strip(), rest[delimiter.end():].strip()
    else:
        words = rest.split()
        if len(words) < 4:
            return None
        target, needle = " ".join(words[:-1]), words[-1]
    target = target.strip(" «»\"'“”")
    needle = needle.strip(" «»\"'“”")
    # «Поищи в ресурсе База …» — «ресурсе» is filler, not part of the title.
    target = re.sub(r"(?i)^(?:ресурс\w*|баз\w*)\s+(?=\S)", "", target).strip()
    needle = re.sub(r"(?i)^(?:про|о|об)\s+", "", needle).strip()
    if len(target.split()) < 2 or not needle or len(needle) > 100:
        return None
    return target, needle


RESOURCE_LOOKUP_QUERY = re.compile(
    r"(?i)^(?:найди|поищи|подбери|есть\s+ли|покажи)\s+"
    r"(?P<kind>баз\w*|ресурс\w*|онтологи\w*|справочник\w*|систем\w*)"
    r"(?:\s+(?:по|про|со|с|об|о))?\s+(?P<term>.+?)[?!.]*$"
)
FOLDER_LIST_QUERY = re.compile(
    r"(?i)^(?:покажи|что\s+(?:есть|находится|лежит)|список|перечисли|выведи|какие\s+(?:файлы|ресурсы))"
    r"(?:\s+(?:содержим\w*|файл\w*|ресурс\w*))?"
    r"(?:"
    # «… папки Загрузки» / «… каталога X»
    r"\s+(?:папк\w*|каталог\w*)\s+(?P<folder>[^?!.]+)"
    # «… в папке Загрузки» / «… в Загрузках» / «… в фонде»
    r"|\s+(?:в|во|внутри)\s+(?:(?:папке|папки|папку|каталоге|каталога|каталог)\b(?:\s+(?P<folder2>[^?!.]+))?"
    r"|(?P<folder3>загрузк\w*|фонд\w*))"
    r")[?!.]*$"
)
LIMIT_LIST_QUERY = re.compile(
    r"(?i)^(?:покажи|выведи|перечисли|дай)\s+"
    r"(?:(?:первые|первых|начальные)\s+)?"
    r"(?P<count>\d{1,3}|пять|десять|три)\s+(?:запис\w*|элемент\w*|строк\w*)\s+"
    r"(?P<target>.+?)[?!.]*$"
)


def resource_lookup_question(text):
    """Return the search term for «найди базу по металлам».

    Only a title lookup belongs here. A question about the contents of a named
    resource («найди в Базе … слово аргон») or about the fund stays elsewhere.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    if re.search(r"(?i)\bв\s+(?:базе|ресурсе|онтологии|классе)\b", text):
        return None
    if re.search(r"(?i)\bфонд\w*|\bкаталог\w*", text):
        return None
    if root_children_question(text):
        # «Найди базу X и перечисли классы под корнем» is answered by the
        # root-children path; treating it as a title lookup would drop the task.
        return None
    match = RESOURCE_LOOKUP_QUERY.match(text.strip())
    if not match:
        return None
    term = " ".join(match.group("term").split())
    if not term or len(term) > 100:
        return None
    # A title phrase never contains a second imperative. «Найди базу X и
    # перечисли классы под корнем» is a two-step task: the whole tail once became
    # the searched title, and no resource could match that phrase. Such requests
    # belong to the dedicated multi-step paths or to the model, not to a lookup.
    if re.search(r"(?i)\b(?:перечисли|покажи|прочитай|посчитай|укажи|выведи|"
                 r"сравни|назови|опиши|найди|посчитай)\w*\b", term):
        return None
    if len(term.split()) > 8:
        return None
    return term


ROOT_CHILDREN_QUERY = re.compile(
    r"(?i)(?:перечисли|покажи|выведи|назови|дай|какие|список)\s+"
    r"(?P<what>класс\w*|запис\w*|элемент\w*|ресурс\w*|дочерн\w*|ветк\w*|раздел\w*|"
    r"марк\w*|потомк\w*)"
    r"(?:\s+непосредственно)?\s+(?:под|в|у)\s+"
    r"(?:(?:её|его|их|этого|этой)\s+)?(?:корн\w*|начал\w*|вершин\w*)"
)
RESOURCE_PHRASE = re.compile(
    r"(?i)(?:найди|найти|прочитай|открой|выбери)?\s*"
    r"(?:баз\w*|ресурс\w*|онтологи\w*|справочник\w*|систем\w*)\s+"
    r"(?P<target>.+?)(?:\s*,|\s+и\s+(?:перечисл|покаж|вывед|назов|дай|посчит|укаж)|$)"
)


def root_children_question(text):
    """Return (what, target) for «перечисли классы под корнем Базы …».

    The examples ship this exact wording, so it must list the real top-level
    children of the named resource instead of being read as a title search.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text):
        return None
    if re.search(r"(?i)\([0-9]+\)\s*[^)]*\)|[0-9]", text):
        return None
    match = ROOT_CHILDREN_QUERY.search(text)
    if not match:
        return None
    target = RESOURCE_PHRASE.search(text)
    if not target:
        return None
    phrase = " ".join(target.group("target").split()).strip(" «»\"'“”?!.,;:")
    if not phrase or len(phrase.split()) > 8:
        return None
    if re.search(r"(?i)\b(?:перечисли|покажи|прочитай|посчитай|укажи|выведи|"
                 r"сравни|назови|опиши|найди)\w*\b", phrase):
        return None
    return match.group("what"), phrase


def folder_list_question(text):
    """Return the folder name for «покажи содержимое папки Загрузки».

    The fund listing needs a web session. This parser only extracts the folder
    so the answer can name it and explain what is missing.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    match = FOLDER_LIST_QUERY.match(text.strip())
    if not match:
        return None
    folder = (match.group("folder") or match.group("folder2")
              or match.group("folder3") or "").strip(" «»\"'“”")
    if folder:
        folder = re.sub(r"(?i)^(?:папк\w*|каталог\w*)\s+", "", folder).strip(" «»\"'“”")
    if not folder:
        # «в Загрузках» / «в фонде» — the folder is in the preposition itself.
        low = text.casefold()
        if "загрузк" in low:
            folder = "Загрузки"
        elif "фонд" in low:
            folder = ""
        else:
            return None
    if re.fullmatch(r"(?i)загрузк\w*", folder):
        folder = "Загрузки"
    return folder


def limit_list_question(text):
    """Return (count, resource phrase) for «покажи первые 5 записей Базы …»."""
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text):
        return None
    # «первые N» is the question itself here, not a request to shorten a previous
    # answer, so OUTPUT_CHANGE is not applied to this wording.
    if re.search(r"(?i)короче|кратко|таблиц|пункт|жирн|курсив|по\s+алфавиту", text):
        return None
    match = LIMIT_LIST_QUERY.match(text.strip())
    if not match:
        return None
    raw = match.group("count").casefold()
    count = {"пять": 5, "десять": 10, "три": 3}.get(raw)
    if count is None:
        count = int(raw)
    if not 1 <= count <= 50:
        return None
    target = " ".join(match.group("target").split()).strip(" «»\"'“”")
    if not target:
        return None
    return count, target


CATALOG_LIST_QUERY = re.compile(
    r"(?i)^(?:(?:покажи|перечисли|выведи|дай|какие|что)\s+)?"
    r"(?:(?:все|доступные|настроенные)\s+)?"
    r"(?:базы(?:\s+данных)?|ресурсы|источники|инфоресурсы)\b"
    r"(?:\s+(?:есть\s+)?(?:в|у)\s+(?:каталоге|списке|системе))?"
    r"(?:\s+(?:доступн\w*|настроен\w*))?"
    r"(?:\s+(?:в|у)\s+(?:каталоге|списке|системе))?"
    r"[?!.]*$"
)
CATALOG_COUNT_QUERY = re.compile(
    r"(?i)^сколько\s+(?:всего\s+)?(?:баз(?:\s+данных)?|ресурсов|инфоресурсов)\b"
    r"(?:\s+(?:доступн\w*|настроен\w*))?"
    r"(?:\s+(?:в|у)\s+(?:каталоге|списке|системе))?"
    r"[?!.]*$"
)
CATALOG_LARGEST_QUERY = re.compile(
    r"(?i)^(?:какой|которая|какая)\s+(?:из\s+)?(?:баз\w*|ресурс\w*)\s+"
    r"(?:сам\w*\s+)?(?:больш\w*|крупн\w*|объёмн\w*|объемн\w*)"
    r"[?!.]*$"
)


def catalog_list_question(text):
    """True for «покажи все базы», «какие ресурсы в каталоге»."""
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    return bool(CATALOG_LIST_QUERY.fullmatch(text.strip()))


def catalog_count_question(text):
    """True for «сколько ресурсов в каталоге»."""
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    return bool(CATALOG_COUNT_QUERY.fullmatch(text.strip()))


def catalog_largest_question(text):
    """True for «какой ресурс самый большой».

    The catalog exposes no size, so this must be refused honestly rather than
    answered with a guessed title.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    return bool(CATALOG_LARGEST_QUERY.fullmatch(text.strip()))


def gas_class_list_question(text):
    """Return True for «перечисли классы газов» / «какие классы есть в базе газов».

    «Марки» and «сорта» are records inside a class, not classes, so they are
    excluded. The answer comes from one composition export (base=*).
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text):
        return None
    value = normalize(text)
    if not re.search(r"(?i)класс", value):
        return None
    if re.search(r"(?i)марок|марк|сорт", value):
        return None
    if detect_bases(text):
        # «Покажи записи класса Газы на основе Аргона» names one class.
        return None
    if not (re.search(r"(?i)как|перечисли|список|покажи|назови|какие|сколько", value)
            or "газ" in value):
        return None
    return True


FOLLOW_UP_QUERY = re.compile(
    r"(?i)^(?:а\s+|и\s+|ну\s+)?(?:"
    r"какие(?:\s+(?:именно|ещё|еще|это|они|марки|сорта|из\s+них))?"
    r"|каких(?:\s+именно)?"
    r"|какой(?:\s+именно)?"
    r"|назови(?:\s+(?:их|все|всё|марки|сорта|список))?"
    r"|перечисли(?:\s+(?:их|все|всё|марки|сорта))?"
    r"|покажи(?:\s+(?:их|все|всё|список|марки))?"
    r"|список(?:\s+(?:их|марок|сортов))?"
    r"|что\s+(?:именно|конкретно)"
    r")[\s?!.]*$"
)


def follow_up_question(text):
    """True for a bare «Какие?» that only makes sense against the previous answer.

    Such a word carries no subject and no tool arguments, so it must be answered
    from remembered context; sending it to the model produces an uncited reply.
    """
    return bool(FOLLOW_UP_QUERY.match(text.strip()))


def gas_grades_count_question(text):
    """Return the classes for «сколько марок у аргона и гелия».

    A count for two named classes must tally each class from its own export;
    a scan of the whole database would return one number and hide the split.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text):
        return None
    value = normalize(text)
    if not re.search(r"(?i)сколько|число|количеств", value):
        return None
    if not re.search(r"(?i)марок|марк|сорт", value):
        return None
    if re.search(r"(?i)баз|всех\s+газ", value):
        # «сколько всего марок в базе газов» is the whole-database total.
        return None
    bases = detect_bases(text)
    if len(bases) < 2:
        return None
    return bases


def gas_database_totals_question(text):
    """True for «сколько всего марок в базе газов» — a count over all classes."""
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text):
        return None
    value = normalize(text)
    if not re.search(r"(?i)(?:сколько|всего|общее\s+число)", value):
        return None
    if not re.search(r"(?i)марок|марк|сорт", value):
        return None
    if not re.search(r"(?i)баз|всех\s+газ|в\s+газ", value):
        return None
    return True


def gas_grades_list_question(text):
    """Return the class whose grade list is requested («Покажи все марки аргона»).

    Counts and plain listings need no model choice: the class export already has
    every grade. Questions about one grade («… марка 6.0») are handled separately.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text):
        return None
    if not (GRADES_LIST_QUERY.search(text) or re.search(r"(?i)запис\w*\s+класса", text)):
        return None
    if re.search(r"[0-9]", text):
        return None
    if RANKING_QUERY.search(text):
        # Ordering is its own fast path; a plain listing would lose the order.
        return None
    bases = detect_bases(text)
    if len(bases) != 1:
        return None
    return bases[0]


PERCENT_RANKING_QUERY = re.compile(
    r"(?i)(?:отранжир\w*|ранжир\w*|отсортир\w*|сортир\w*|упорядоч\w*|рейтинг\w*)"
)
PERCENT_MARKER = re.compile(r"(?i)процент|дол\w*|%|содержан")


def percent_ranking_question(text):
    """Return the resource phrase for «отранжируй записи Базы … по проценту».

    Ranking needs one exact percentage path. When the question names no
    component and no path, the honest answer is the numeric data actually read,
    not a guess at which percentage the user meant.
    """
    if CONTINUATION.search(text) or OUTPUT_CHANGE.search(text):
        return None
    # «Отсортируй записи … по проценту» is the question itself, not a request to
    # reorder a previous answer, so the ranking verb is removed before the
    # mutation check.
    without_ranking = PERCENT_RANKING_QUERY.sub("", text, count=1)
    if MUTATION_COMMAND.search(without_ranking):
        return None
    if not PERCENT_RANKING_QUERY.search(text) or not PERCENT_MARKER.search(text):
        return None
    if detect_bases(text):
        # A named gas class has its own deterministic ranking path.
        return None
    match = re.search(r"(?i)(?:запис\w*|ресурс\w*|баз\w*)\s+(?P<target>[^?!.]+?)(?:\s+по\s+|$)",
                      text)
    if not match:
        return None
    target = match.group("target").strip(" «»\"'“”")
    if not target or len(target.split()) < 2:
        return None
    return target


def gas_ranking_question(text):
    """Return (base, descending) for «отсортируй марки аргона по содержанию».

    The class export is already ranked by the main-gas share, so the answer needs
    no model choice. «а теперь наоборот»-style transformations reference the
    previous answer and are left to the model path.
    """
    if CONTINUATION.search(text):
        return None
    if not RANKING_QUERY.search(text):
        return None
    bases = detect_bases(text)
    if len(bases) != 1:
        return None
    return bases[0], "по возрастанию" not in text.casefold()


def gas_class_question(text):
    """Return the single gas class asked about, for class-level composition questions.

    «Какие примеси имеет аргон?», «Состав гелия», «Покажи примеси метана» can be
    answered from one analyze_gas_composition call. Questions about a specific grade
    («… в марке 6.0»), a percentage, two gases, or a transformation of the previous
    answer are left to the model path.
    """
    if MUTATION_COMMAND.search(text) or CONTINUATION.search(text) or OUTPUT_CHANGE.search(text):
        return None
    if not (COMPOSITION_QUERY.search(text) or IMPURITY_QUERY.search(text)):
        return None
    if GASES_WITH_IMPURITY.search(text):
        # «Какие газы содержат кислород?» — обратный поиск, а не состав кислорода.
        return None
    bases = detect_bases(text)
    if len(bases) != 1:
        return None
    base = bases[0]
    if not plain_composition_question(text, base):
        return None
    rest = text.casefold()
    for marker in ("марк", "сорт", "класс", "%", "процент", "дол", "чистот"):
        if marker in rest:
            return None
    return base


# A repeat may reuse the previous model step only when the request asks for the
# same information again. Transformative commands ("удвой", "добавь", "умножь на
# два") act on the previous answer, so their repeat must see it instead of
# rolling history back to the state before that answer existed.
MUTATION_COMMAND = re.compile(
    r"(?i)(?:удво|увелич|уменьш|добав|убери|убрать|удали|отними|прибав|умнож|раздели|"
    r"продублир|пересчита|перестрой|дополни|сократи|расшир|продолжи|"
    r"отсортиру\w*|сортир\w*|отфильтру\w*|фильтр\w*|переведи|перевод\w*|"
    r"переимену\w*|объедини\w*|соедини\w*|разбей|вставь|замени\w*|"
    r"переформатиру\w*|сформиру\w*|оформи\w*|сведи|подытож\w*|суммиру\w*|"
    r"пронумеру\w*|подчеркни\w*|"
    r"повтори\s+ещё|сделай\s+ещё|ещё\s+раз\s+(?:удвой|добавь|умножь|увеличь|уменьши|прибавь|"
    r"отними|раздели|пересчитай|сократи|расширь|продолжи|отсортируй|переставь))"
)
# References to the previous turn make the new message a continuation, never a
# retry of the same turn, even if it starts with an interrogative word.
CONTINUATION = re.compile(
    r"(?i)(?<![\w])(?:это|этот|эта|эти|этого|этому|этим|этой|той|того|"
    r"предыдущ\w*|выше|вышеуказанн\w*|последн\w*|ещё|еще|теперь|тогда|также|"
    r"этих|этими|оных|него|неё|нему|ней|них|ними)(?![\w])"
)
INFORMATION_REQUEST = re.compile(
    r"(?i)(?:^|[^\w])(?:что|кто|как(?:ой|ая|ое|ие|их|им|ими|ов|ова|овы)?|каков\w*|"
    r"сколько|где|когда|почему|зачем|чем|чего|чему|"
    r"прочитай|покажи|найди|перечисли|выведи|посчитай|сравни|опиши|расскажи|"
    r"проверь|назови|дай|есть\s+ли|можно\s+ли|является\s+ли)(?:[^\w]|$)"
)
# Words that ask for a different rendering of the previous answer rather than a
# new fact. They must keep the full history even when the wording looks like a
# question («а можно покороче?»).
OUTPUT_CHANGE = re.compile(
    r"(?i)(?:короче|кратко|кратче|подробн|полностью|целиком|таблиц|списк|"
    r"пункт|маркирован|жирн|курсив|выдели|оформ|формат|"
    r"первы|последн|только|кроме|без\s|кажд|"
    r"по\s+алфавиту|по\s+убыванию|по\s+возрастанию)"
)
ANSWER_TRANSFORM = re.compile(
    r"(?i)^(?:(?:а теперь|теперь|ещ[её] раз)\s+)?(?:умножь|удвой|раздели|прибавь|отними|"
    r"просуммируй|суммируй|пересчитай|сократи|переформулируй|переформатируй|подытожь|"
    r"переведи|оформи|отсортируй|отфильтруй|продолжи|короче|кратче)\b"
)
EARLIER_ANSWER = re.compile(r"(?i)\b(?:перв(?:ый|ого)\s+(?:ответ|вопрос)\w*|\w+\s+(?:шага|шагов|сообщения|сообщений)\s+назад)\b")
CHANGE_SELECTION = re.compile(r"(?i)\b(?:выбери|подбери|возьми)\s+друг(?:ую|ой|ое)\b")
WIRE_CONTEXT = re.compile(r"(?i)\b(?:выбранн|найденн|текущ|эт)\w*\s+марк\w*\b")
EXPLICIT_REPEAT = {"повтори", "повтори ещё раз", "ещё раз", "еще раз", "то же самое",
                   "ответь ещё раз", "ответь еще раз", "повтори ответ", "покажи ещё раз"}
# Absence of impurities may only be claimed after a composition-grade read,
# never from a single grade node or a shallow fragment.
ABSENCE_CLAIM = re.compile(
    r"(?i)(?:не\s+найден|не\s+обнаружен|не\s+зафиксирован|не\s+содерж|"
    r"примес\w*\s+нет|нет\s+примес|отсутств\w*|"
    r"только\s+(?:один|одна|одно)\s+(?:элемент|компонент|примес))"
)
# Structural questions need a fragment deeper than depth 0: the root alone has no
# children by construction, so "no links" over a depth-0 export is a false negative.
STRUCTURE_QUERY = re.compile(r"(?i)(?:связ|связк|ребр|рёбер|вершин|потомк|дочерн|структур|"
                             r"подграф|дерев)")
STRUCTURE_ABSENCE = re.compile(
    r"(?i)(?:нет\s+(?:связ|ребр|рёбер|вершин|потомк|дочерн)|"
    r"связ\w*\s+(?:нет|отсутств)|"
    r"(?:0|ноль|ни\s+одн\w*)\s+(?:связ|ребр|рёбер|вершин|потомк)|"
    r"не\s+(?:найден|обнаружен|содерж)\w*\s+(?:связ|ребр|вершин|потомк))"
)
STRUCTURE_QUESTION = re.compile(
    r"(?i)^(?:сколько|посчитай|подсчитай)\s+(?:всего\s+)?"
    r"(?P<metric>вершин|узлов|связей|рёбер|ребер|записей|элементов|ресурсов|объектов)\b.*?\b(?:в|у|для)\s+"
    r"(?P<target>.+?)\s*\??$"
)
STRUCTURE_TARGET_STOPWORDS = {"базе", "базы", "база", "базой", "ресурсе", "ресурса", "ресурс",
                              "графе", "графа", "граф", "подграфе", "подграфа", "подграф",
                              "фонде", "фонда", "файле", "файла", "выгрузке", "выгрузки"}


def resource_query_candidates(target):
    """Return fallback catalog queries for an inflected title phrase.

    The catalog matches a substring of title+path, so «Базы свойств материалов»
    misses «База свойств материалов» while matching the ontology copy. Trying
    the leading noun both ways, and the longest word, recovers the plain base.
    """
    words = [word for word in re.findall(r"[\w.+-]+", normalize(target))
             if word and word not in STRUCTURE_TARGET_STOPWORDS]
    candidates = []
    if words:
        head = words[0]
        for form in ("база", "базы", "базу", "базой", "ресурс", "ресурсы"):
            if stem(head) == stem(form) and form != head:
                candidates.append(" ".join([form, *words[1:]]))
    # Drop a leading generic noun and keep the distinctive part.
    if len(words) > 2 and stem(words[0]) in {stem("база"), stem("ресурс")}:
        candidates.append(" ".join(words[1:]))
    for size in range(len(words), 0, -1):
        for start in range(len(words) - size + 1):
            candidate = " ".join(words[start:start + size])
            if candidate not in candidates:
                candidates.append(candidate)
    # The catalog matches a substring, so a bare stem («металл» for «металлам»)
    # is the fallback that finds «База металлопроволочных материалов».
    for word in words:
        rooted = stem(word)
        if rooted != word and len(rooted) >= 3 and rooted not in candidates:
            candidates.append(rooted)
    return candidates[:8]


def pick_catalog_resource(rows, question):
    """Choose the catalogue row that shares the most stems with the question.

    A substring match alone is not enough: «Онтология базы свойств материалов»
    and «База свойств материалов» both contain «свойств материалов». Word overlap
    keeps the ontology when the question names it, and the plain base otherwise.
    """
    query_stems = {stem(word) for word in re.findall(r"[\w.+-]+", normalize(question))
                   if len(word) >= 3}

    def score(row):
        title = row["title"].casefold()
        title_stems = {stem(word) for word in re.findall(r"[\w.+-]+", title) if len(word) >= 3}
        # Words in the title that the question never mentions («онтология» for a
        # request about the plain base) are the strongest mismatch signal.
        missing = len(title_stems - query_stems)
        overlap = len(query_stems & title_stems)
        return (missing, -overlap,
                not title.startswith("база"),
                "онтолог" in title and "онтолог" not in normalize(question),
                len(row["title"]),
                row["path"])

    return sorted(rows, key=score)[0]


def structure_count_question(text):
    """Return (metric, candidate resource queries) for «сколько вершин в …».

    The catalog matches a substring of title+path, so an inflected phrase like
    «Базе технологических газов» is tried whole and then with the leading noun
    removed. Counting at depth 0 is never used: the root alone has no edges.
    """
    match = STRUCTURE_QUESTION.match(text.strip())
    if not match:
        return None
    measure = match.group("metric").casefold()
    if measure in {"связей", "рёбер", "ребер"}:
        metric = "edges"
    elif measure in {"записей", "элементов", "ресурсов", "объектов"}:
        metric = "records"
    else:
        metric = "nodes"
    target = match.group("target").casefold()
    if re.search(r"(?i)\bфонд\w*|\bкаталог\w*|\bсписк\w*", target):
        # A count over the fund or the catalogue is not a count inside a resource.
        return None
    words = [word for word in re.findall(r"[\w.+-]+", target)
             if word not in STRUCTURE_TARGET_STOPWORDS]
    if not words:
        return None
    candidates = []
    for size in range(len(words), 0, -1):
        for start in range(len(words) - size + 1):
            candidate = " ".join(words[start:start + size])
            if candidate and candidate not in candidates:
                candidates.append(candidate)
    return metric, candidates[:6]


STRUCTURE_METRIC = re.compile(
    r"(?i)(?:\b\d+\b|одн\w+|два|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"\d+\s*(?:вершин|связ|ребр|рёбер|потомк))"
)
DEPTH_READ_QUESTION = re.compile(
    r"(?i)^(?:покажи|прочитай|выведи|открой)\s+(?:мне\s+)?"
    r"(?:подграф|фрагмент|структуру|дерево|ветку|корень)\b"
    r"(?P<target>.*?)\s*\??$"
)
DEPTH_NUMBER = re.compile(r"(?i)(?:глубин\w*|depth)\s*[=:]?\s*(?P<depth>[0-3])\b")
DEPTH_WORD = re.compile(r"(?i)(?:на\s+)?глубин\w*\s+(?P<depth>один|два|три|ноль)\b")
DEPTH_WORDS = {"ноль": 0, "один": 1, "два": 2, "три": 3}


def explicit_depth_question(text):
    """Return (candidates, depth) for «Покажи подграф Базы … глубины 2».

    With no stated depth a structure question reads one level, and the answer
    names that depth. A root question reads depth 0.
    """
    if CONTINUATION.search(text) or MUTATION_COMMAND.search(text) or OUTPUT_CHANGE.search(text):
        return None
    match = DEPTH_READ_QUESTION.match(text.strip())
    if not match:
        return None
    number = DEPTH_NUMBER.search(text)
    word = DEPTH_WORD.search(text)
    if number:
        depth = int(number.group("depth"))
    elif word:
        depth = DEPTH_WORDS[word.group("depth").casefold()]
    elif re.search(r"(?i)^(?:покажи|прочитай|выведи|открой)\s+(?:мне\s+)?корень", text):
        depth = 0
    else:
        # «Покажи структуру базы» has no depth: one level is the honest default,
        # and the answer says which depth was read.
        depth = 1
    target = DEPTH_NUMBER.sub("", DEPTH_WORD.sub("", match.group("target")))
    # «на глубину 1» leaves a stray «на» that is not part of any title.
    words = [word for word in re.findall(r"[\w.+-]+", target.casefold())
             if word not in STRUCTURE_TARGET_STOPWORDS and word not in {"на", "в", "с"}]
    if not words:
        return None
    candidates = []
    for size in range(len(words), 0, -1):
        for start in range(len(words) - size + 1):
            candidate = " ".join(words[start:start + size]).strip(" «»\"'")
            if candidate and candidate not in candidates:
                candidates.append(candidate)
    return candidates[:6], depth


def should_replay_repeat(text):
    """Roll the previous turn back only for a genuine re-ask of the same information.

    The rollback is an optimisation for exact retries, so it must be conservative:
    losing the previous answer is worse than re-running the model. A repeat is a
    replay only when it carries a positive "ask again" signal and no marker that
    points at the previous answer, asks to transform the output, or names an
    operation. Anything else becomes a new turn over the current state.
    """
    value = text.strip()
    if (MUTATION_COMMAND.search(value) or CONTINUATION.search(value) or OUTPUT_CHANGE.search(value)
            or WIRE_CONTEXT.search(value) or CHANGE_SELECTION.search(value) or ANSWER_TRANSFORM.search(value)):
        return False
    if value.casefold() in EXPLICIT_REPEAT:
        return True
    if INFORMATION_REQUEST.search(value):
        return True
    # A bare data reference («Аргон …, марка 6,0») is not a command, so repeating
    # it is safe. Require a concrete literal; an unknown imperative has none.
    return bool(re.search(r"[0-9«»\"']", value))


CYRILLIC = re.compile(r"[А-Яа-яЁё]")
LATIN = re.compile(r"[A-Za-z]")
# Function words of an English reasoning paragraph. Chemical formulas and units
# do not contain them, so a legitimate Russian answer with «CO₂ / Ar» is kept.
LEAK_WORDS = re.compile(
    r"(?i)\b(?:the|we|need|this|that|these|those|there|is|are|was|were|let'?s|"
    r"so|but|and|of|in|to|for|with|count|answer|question|graph|shows?|"
    r"total|under|marks?|number|first|next|then|also|however|should|would|"
    r"successors?|records?)\b"
)


def strip_reasoning_leak(text):
    """Drop an English reasoning block prepended to a Russian answer.

    Some local models emit their plan («We need number of marks…») before the
    real answer. The plan is neither cited nor addressed to the user, so leading
    English paragraphs are removed when a Cyrillic answer follows.
    """
    paragraphs = text.split("\n\n")
    joiner = "\n\n"
    if len(paragraphs) < 2:
        paragraphs = text.split("\n")
        joiner = "\n"
    cut = 0
    for index, part in enumerate(paragraphs):
        latin = len(LATIN.findall(part))
        cyrillic = len(CYRILLIC.findall(part))
        words = {word.casefold() for word in LEAK_WORDS.findall(part)}
        if latin <= cyrillic or latin < 8 or not words:
            break
        cut = index + 1
    if not cut or cut >= len(paragraphs):
        return text
    rest = joiner.join(paragraphs[cut:]).strip()
    return rest if CYRILLIC.search(rest) else text


def source_footer(resource, data=None, depth=None):
    """One provenance line: resource title, IACPaaS resource id, depth and export step."""
    data = data or {}
    depth = data.get("requested_depth") if depth is None else depth
    ident = f", id {resource['resource_id']}" if resource.get("resource_id") else ""
    digest = (data.get("export_sha256") or "")[:12]
    step = f", шаг {digest}…" if digest else ""
    return (f"Источник — «{resource['title']}»{ident}, живой API IACPaaS, "
            f"глубина {depth}{step}.")


def normalized_question(text):
    return " ".join(text.casefold().split())


def has_composition_evidence(refs):
    """Numeric component shares, not merely a grade node or a container label."""
    for ref in refs:
        fields = ref.get("fields") or {}
        trail = " / ".join(ref.get("trail") or []).casefold()
        if "доли компонентов" in trail and fields.get("meta") == "Числовое значение":
            return True
    return False


PROPERTY_QUERY = re.compile(
    r"(?i)(?:тяжел\w*|легче|легк\w*|плотн\w*|цвет\w*|запах\w*|температур\w*|"
    r"кипен\w*|плав\w*|давлен\w*|вязк\w*|растворим\w*|токсич\w*|горюч\w*|"
    r"взрывоопас\w*|реагир\w*|смеша\w*|смеси\w*|сварк\w*|дыш\w*|"
    r"применя\w*|использу\w*|стоит|стоимость|цен[аыу]|дорог\w*|дешев\w*|"
    r"вредн\w*|опасн\w*|вкус\w*)"
)


# Words that imply a gas without naming one: «чем дышат», «для сварки».
IMPLICIT_GAS_QUERY = re.compile(
    r"(?i)(?:дыш\w*|дыхан\w*|акваланг\w*|сварк\w*|сварщик\w*|баллон\w*|"
    r"атмосфер\w*|воздух\w*|дыхательн\w*)"
)


def needs_data_properties(question):
    """True when a question asks about a gas property, not just a resource listing.

    Such a question must be answered from a read, never from general knowledge:
    the resource may have the property, and if it does not, that is the answer.
    """
    if not (GAS_QUERY.search(question) or IMPLICIT_GAS_QUERY.search(question)):
        return False
    return bool(PROPERTY_QUERY.search(question) or IMPLICIT_GAS_QUERY.search(question))


# A request to show, read, list or count the contents of a resource. The answer
# must come from a real read: «покажи записи базы» describes records, not a title.
CONTENT_REQUEST_QUERY = re.compile(
    r"(?i)(?:покаж\w*|перечисл\w*|вывед\w*|прочит\w*|посчит\w*|назов\w*|"
    r"список|содержим\w*|сколько|какие\s+(?:запис\w*|класс\w*|марк\w*|"
    r"ресурс\w*|элемент\w*|ветк\w*|раздел\w*))"
)
CONTENT_OBJECT_QUERY = re.compile(
    r"(?i)(?:запис\w*|класс\w*|марк\w*|ресурс\w*|элемент\w*|ветк\w*|"
    r"раздел\w*|содержим\w*|вершин\w*|связ\w*|корн\w*|фрагмент\w*|"
    r"баз\w*|онтологи\w*|справочник\w*|каталог\w*)"
)


def needs_data_content(question):
    """True when the user asks what a resource contains.

    Such a request is a promise to read: a fluent description of the resource,
    its depth or its records without one read is a fabrication, even if the
    title happens to be real.
    """
    return bool(CONTENT_REQUEST_QUERY.search(question) and CONTENT_OBJECT_QUERY.search(question))


def needs_composition_answer(question):
    return bool(COMPOSITION_QUERY.search(question) and (GAS_QUERY.search(question) or detect_bases(question)))


def needs_impurity_answer(question):
    """Only impurity questions may be blocked by the absence guard."""
    return bool(IMPURITY_QUERY.search(question) and (GAS_QUERY.search(question) or detect_bases(question)))


class AgentError(Exception):
    """A curated, credential-free message suitable for the terminal."""


@dataclass
class Call:
    id: str
    name: str
    arguments: object


@dataclass
class Turn:
    calls: list[Call] = field(default_factory=list)
    text: str = ""


@dataclass
class RetryContext:
    question: str
    history_length: int
    paths: set
    evidence: dict
    resources: dict
    repeated: bool = False
    calls: int = 0


def failure(code, message, hint):
    return {"ok": False, "data": None, "error": {"code": code, "message": message, "hint": hint}}


def _history_text(item):
    """Assistant text of a stored history entry, across provider adapters."""
    if not isinstance(item, dict):
        return None
    text = item.get("content")
    if isinstance(text, str):
        return text
    if isinstance(text, list):
        parts = [part.get("text") for part in text
                 if isinstance(part, dict) and isinstance(part.get("text"), str)]
        return "\n".join(parts)
    return None


def _rewrite_assistant(item, text):
    """Replace the text of the last stored assistant message, keeping its shape.

    OpenAI Responses keeps whole output items, chat adapters keep a message dict.
    Rewriting in place avoids appending a second assistant turn for guard text.
    """
    if not isinstance(item, dict) or item.get("role") != "assistant":
        return False
    content = item.get("content")
    if isinstance(content, str):
        item["content"] = text
        return True
    if isinstance(content, list):
        item["content"] = [{"type": "text", "text": text}]
        return True
    return False


def matches_folder_request(question, tool, arguments):
    """Only the current user message may authorize a mutation and its target."""
    def literal(value):
        value = re.escape(value)
        return rf'(?:«{value}»|"{value}"|`{value}`|{value})'

    prefix = r"(?i:(?:пожалуйста[\s,]+)?)"
    suffix = r"(?i:(?:\s+(?:в\s+)?IACPaaS)?)[.!]?"
    folder = r"(?i:(?:(?:тестовую|пустую|учебную)\s+)?(?:папку|каталог)\s+)"
    if tool == "delete_folder":
        path = literal(arguments["path"])
        command = rf"(?:(?i:удали(?:те)?\s+){folder}{path}|(?i:перемести(?:те)?\s+)(?:{folder})?{path}(?i:\s+в\s+корзину))"
    else:
        parent, name = arguments["parent"], arguments["name"]
        if parent:
            target = rf"(?:{literal(parent + '/' + name)}|{literal(name)}(?i:\s+(?:внутри|в\s+папке|в)\s+){literal(parent)})"
        else:
            target = literal(name) + r"(?i:(?:\s+в\s+корне(?:\s+фонда)?)?)"
        command = rf"(?i:создай(?:те)?\s+){folder}{target}"
        if description := arguments.get("description"):
            command += rf"(?i:\s+с\s+описанием\s+){literal(description)}"
    return re.fullmatch(prefix + command + suffix, question.strip()) is not None


MAX_TOOL_CONTEXT_CHARS = 12_000
TOOL_CONTEXT_LIST_LIMIT = 5


def compact_tool_result(result, refs, limit=MAX_TOOL_CONTEXT_CHARS):
    """Keep a tool result small enough for weak local models, without hiding evidence.

    The full validated result stays in the trace and is used for citation checks;
    only the copy sent to the model is trimmed. Every list is cut to a few heads,
    long strings are shortened, and the model is told what was omitted. If even
    that is too large, the list limit and string budget shrink step by step
    before the last-resort fallback drops the payload.
    """
    def build(list_limit, text_limit):
        def trim(value):
            if isinstance(value, dict):
                return {key: trim(item) for key, item in value.items()}
            if isinstance(value, list):
                return [trim(item) for item in value[:list_limit]]
            if isinstance(value, str) and len(value) > text_limit:
                return value[:text_limit] + "…"
            return value

        compact = trim(result)
        omitted = []

        def note_list(container, keys):
            for key in keys:
                items = container.get(key)
                if isinstance(items, list) and len(items) > list_limit:
                    omitted.append(f"{key}: ещё {len(items) - list_limit}")

        data, original = compact.get("data"), result.get("data")
        if isinstance(data, dict) and isinstance(original, dict):
            note_list(original, ("matches", "resources", "results", "descendants", "ranking",
                                 "records", "groups", "common_impurities", "left_only", "right_only"))
            if isinstance(original.get("root"), dict):
                note_list(original["root"], ("successors",))
            for source, kept in zip(original.get("groups") or [], data.get("groups") or []):
                if isinstance(source, dict) and isinstance(kept, dict):
                    note_list(source, ("records",))
                    for source_row, kept_row in zip(source.get("records") or [], kept.get("records") or []):
                        if isinstance(source_row, dict) and isinstance(kept_row, dict):
                            note_list(source_row, ("shares",))
            for source, kept in zip(original.get("ranking") or [], data.get("ranking") or []):
                if isinstance(source, dict) and isinstance(kept, dict):
                    note_list(source, ("record", "composition", "percentage"))
        if omitted:
            compact["context_trimmed"] = ", ".join(omitted)
        if refs:
            # Repeat the export identity once, right next to the ids: models tend to
            # invent a hash when they must scroll back to the payload to copy it.
            first = refs[0]
            compact["export"] = {key: first.get(key) for key in
                                 ("export_sha256", "requested_depth", "source") if first.get(key) is not None}
            compact["evidence_refs"] = [{"id": r["evidence_id"], "pointer": r["pointer"],
                                         "trail": r["trail"]} for r in refs]
        return compact

    compact = build(TOOL_CONTEXT_LIST_LIMIT, 400)
    for list_limit, text_limit in ((3, 240), (2, 160), (1, 120)):
        if len(json.dumps(compact, ensure_ascii=False, sort_keys=True)) <= limit:
            break
        compact = build(list_limit, text_limit)
    if len(json.dumps(compact, ensure_ascii=False, sort_keys=True)) > limit:
        # Hard fallback: keep the status, the error, the export identity and the evidence ids.
        compact = {"ok": result.get("ok"), "data": None, "error": result.get("error"),
                   "context_trimmed": "Результат сокращён по размеру; полный ответ в журнале вызовов.",
                   "export": compact.get("export"),
                   "evidence_refs": compact.get("evidence_refs", [])}
    return compact


class Trace:
    def __init__(self, directory: Path, secrets=()):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"agent-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}.jsonl"
        self.secrets = [s for s in secrets if s]
        self.stream = self.path.open("x", encoding="utf-8")

    def clean(self, value):
        if isinstance(value, dict):
            sensitive = {"password", "token", "accesstoken", "authorization", "apikey", "xapikey", "cookie", "refreshtoken"}
            return {k: "[REDACTED]" if k.lower().replace("_", "").replace("-", "") in sensitive else self.clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.clean(v) for v in value]
        if isinstance(value, str):
            for secret in self.secrets:
                value = value.replace(secret, "[REDACTED]")
        return value

    def add(self, event, **data):
        record = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **data}
        self.stream.write(json.dumps(self.clean(record), ensure_ascii=False) + "\n")
        self.stream.flush()

    def close(self):
        self.stream.close()


class Agent:
    def __init__(self, session, model, trace, max_rounds=8, max_calls=16, *, replay=None):
        self.session, self.model, self.trace = session, model, trace
        self.max_rounds, self.max_calls = max_rounds, max_calls
        self.replay = replay
        self.retry_context = None
        self.write_in_turn = False
        self.user_request = ""
        self.tools = {}
        self.known_paths = set()
        self.known_resources = {}
        self.attempted_writes = set()
        self.evidence = {}
        self.last_grounding = audit_answer('', {})
        self.last_answer_text = ""
        self.calls_in_turn = 0
        self.structure_depth = None
        self.follow_up = None
        self.wire_selection = None
        self.wire_measurement = None
        # Every successful read of this turn, so «Проверить данные» can re-read
        # the same export and compare its digest instead of trusting memory.
        self.turn_reads = []
        # One snapshot per answered turn, so «Проверить данные» under an older
        # answer re-reads that answer's exports, not the latest turn's.
        self.answer_reads = []
        self.answer_index_offset = 0
        self.last_answer_index = None
        self.compactions = []

    async def initialize(self):
        await self.session.initialize()
        for tool in sorted((await self.session.list_tools()).tools, key=lambda t: t.name):
            if tool.name not in ALLOWED_TOOLS:
                continue
            expected_read = tool.name in READ_ONLY_TOOLS
            if not tool.annotations or tool.annotations.readOnlyHint is not expected_read:
                raise AgentError("Аннотации MCP не соответствуют политике инструмента.")
            item = tool.model_dump(mode="json")
            item["inputSchema"]["additionalProperties"] = False
            self.tools[tool.name] = item
        if not READ_TOOLS.issubset(self.tools):
            raise AgentError("MCP-сервер не предоставил четыре ожидаемых инструмента чтения.")
        self.trace.add("tools_discovered", names=sorted(self.tools))

    async def execute(self, call):
        if call.name not in self.tools:
            return failure("POLICY_DENIED", "Инструмент не разрешён.", "Используйте только опубликованные инструменты чтения и каталогов.")
        try:
            arguments = json.loads(call.arguments) if isinstance(call.arguments, str) else call.arguments
            jsonschema.validate(arguments, self.tools[call.name]["inputSchema"])
        except (ValueError, jsonschema.ValidationError, TypeError):
            return failure("INVALID_ARGUMENT", "Аргументы не соответствуют JSON Schema.", "Исправьте аргументы по схеме; глубина 0..3, max_nodes 1..200.")
        if call.name in READ_ONLY_TOOLS - DISCOVERY_TOOLS and arguments.get("path") not in self.known_paths:
            supplied = arguments.get("path", "").strip().casefold()
            candidates = sorted(path for path in self.known_paths if supplied and supplied in {
                path.casefold(), path.rsplit("/", 1)[-1].casefold(),
                self.known_resources.get(path, {}).get("title", "").strip().casefold(),
            })
            if len(candidates) == 1:
                canonical = candidates[0]
                self.trace.add("resource_path_resolved", tool=call.name,
                               supplied=arguments["path"], path=canonical)
                arguments = {**arguments, "path": canonical}
                call.arguments = (json.dumps(arguments, ensure_ascii=False, sort_keys=True)
                                  if isinstance(call.arguments, str) else arguments)
            elif candidates:
                return failure("PATH_AMBIGUOUS", "Название соответствует нескольким подтверждённым ресурсам.",
                               "Выберите точный path: " + "; ".join(candidates[:10]))
            else:
                known = "; ".join(sorted(self.known_paths)[:10])
                return failure("PATH_NOT_DISCOVERED", "Ресурс ещё не найден в каталоге или фонде.",
                               "Сначала вызовите list_inforesources или list_fund_resources и используйте полный path. "
                               + ("Уже подтверждены: " + known if known else "Не подменяйте путь названием базы."))
        if call.name in {"get_subgraph", "count_graph"}:
            try:
                validate_concept_start(arguments.get("start", ""))
            except Fault as exc:
                return failure(exc.code, exc.message, exc.hint)
            if arguments.get("start"):
                return failure("UNCONFIRMED_START", "Агент не передаёт придуманные пути вершин в IACPaaS.",
                               "Оставьте start пустым для чтения корня. Найденную запись читайте через "
                               "read_export_node с pointer и export_sha256, если инструмент доступен; "
                               "для составов газов также доступен analyze_gas_composition.")
        if call.name in WRITE_TOOLS:
            if not matches_folder_request(self.user_request, call.name, arguments):
                return failure("CONFIRMATION_REQUIRED", "Для изменения нужна прямая команда пользователя с точным путём папки.",
                               "Например: «Создай папку Загрузки/Демо» или «Перемести папку Загрузки/Демо в корзину».")
            signature = (call.name, json.dumps(arguments, sort_keys=True, ensure_ascii=False))
            if signature in self.attempted_writes:
                return failure("WRITE_ALREADY_ATTEMPTED", "Этот запрос изменения уже отправлялся в текущем диалоге.",
                               "Проверьте папку в IACPaaS. Для намеренного повторения начните новый диалог.")
            self.attempted_writes.add(signature)
        try:
            response = await self.session.call_tool(call.name, arguments)
        except Exception:
            return failure("MCP_CONNECTION", "Сбой соединения с MCP-сервером.", "Проверьте, что сервер запущен; не подменяйте отсутствующий результат догадкой.")
        result = response.structuredContent
        if result is None:
            return failure("MCP_TOOL_ERROR", "Инструмент вернул ошибку без структурированных данных.", "Проверьте параметры по схеме и журнал сервера.")
        try:
            jsonschema.validate(result, self.tools[call.name]["outputSchema"])
        except (jsonschema.ValidationError, TypeError):
            return failure("MCP_OUTPUT_SCHEMA", "Ответ нарушает выходную схему.", "Прекратите опираться на этот ответ; проверьте версию сервера.")
        if response.isError or not result.get("ok"):
            if result.get("ok"):
                return failure("MCP_TOOL_ERROR", "Сервер отметил результат как ошибку.", "Не используйте его как успешные данные.")
            return result
        data = result.get("data") or {}
        if call.name in DISCOVERY_TOOLS:
            for row in data["resources"]:
                self.known_paths.add(row["path"])
                self.known_resources[row["path"]] = row
        if isinstance(data, dict):
            self._record_verifiable_call(call, data)
        return result

    def _record_verifiable_call(self, call, data):
        """Remember a read whose repeat can be compared by content digest.

        Listings have no digest, so they are verified by re-running the same
        query and comparing the returned rows instead.
        """
        arguments = json.loads(call.arguments) if isinstance(call.arguments, str) else dict(call.arguments)
        if call.name in DISCOVERY_TOOLS:
            snapshot = json.dumps(data.get("resources"), ensure_ascii=False, sort_keys=True)
            self.turn_reads.append({"name": call.name, "arguments": arguments,
                                    "kind": "listing", "snapshot": snapshot,
                                    "path": None, "query": arguments.get("query")})
            return
        if call.name in READ_ONLY_TOOLS and data.get("export_sha256"):
            self.turn_reads.append({"name": call.name, "arguments": arguments,
                                    "kind": "export", "export_sha256": data["export_sha256"],
                                    "depth": data.get("requested_depth"),
                                    "path": (data.get("resource") or {}).get("path")})

    def verification_reads(self, sources):
        reads = self.turn_reads.copy()
        if "read_export_node" not in self.tools:
            return reads
        exports = {(read["path"], read["depth"], read["export_sha256"])
                   for read in reads if read["kind"] == "export"}
        for source in sources:
            path = source["resource"].get("path")
            depth = source.get("requested_depth")
            digest = source.get("export_sha256")
            if not (path and isinstance(depth, int) and digest):
                continue
            key = (path, depth, digest)
            if key in exports:
                continue
            # A cited record can come from a previous turn. Re-read its export
            # by digest, using the root for citations to search/count summaries.
            pointer = source["pointer"]
            if pointer in {"/matches", "/counts"}:
                pointer = ""
            arguments = {"path": path, "pointer": pointer, "export_sha256": digest,
                         "depth": depth, "levels": 0, "max_nodes": 1}
            reads.append({"name": "read_export_node", "arguments": arguments, "kind": "export",
                          "export_sha256": digest, "depth": depth, "path": path})
            exports.add(key)
        return reads

    def record_answer(self, text):
        """Make sure the final text is in the model history for the next turn.

        Adapters that keep the raw provider message already have the answer;
        adding it twice would duplicate the assistant turn and change the replay
        key. If a guard replaced the model text, the stored assistant entry is
        rewritten so history shows what the user actually received.
        """
        add = getattr(self.model, "add_assistant", None)
        history = getattr(self.model, "history", None)
        if add is None or not isinstance(history, list):
            return
        if not history:
            add(text)
            return
        last = history[-1]
        if _history_text(last) == text:
            return
        if _rewrite_assistant(last, text):
            return
        add(text)

    def finish(self, text, evidence=None, absence_checked=False):
        ledger = self.evidence if evidence is None else evidence
        cleaned = strip_reasoning_leak(text)
        if cleaned != text:
            self.trace.add("answer_guard", reason="model_reasoning_leak")
            text = cleaned
        # A depth-0 fragment is the root alone. Counting it is honest only when the
        # user asked about the root (or the answer says which depth was read);
        # otherwise "1 вершина и 0 связей" silently passes off the root as the graph.
        root_asked = re.search(r"(?i)кор(?:ень|н\w*)", self.user_request)
        scoped = re.search(r"(?i)глубин|кор(?:ень|н\w*)|фрагмент", text)
        if (not absence_checked
                and (STRUCTURE_ABSENCE.search(text) or STRUCTURE_METRIC.search(text))
                and self.structure_depth is not None
                and self.structure_depth < 1
                and not root_asked
                and not scoped):
            # A depth-0 export is only the root: it cannot prove there are no
            # children or links. Say what was actually read instead.
            self.trace.add("answer_guard", reason="structure_absence_at_depth_zero")
            text = ("Прочитан только корень ресурса (глубина 0), а у корня по определению "
                    "нет потомков в таком фрагменте. Это не доказывает отсутствие связей.\n\n"
                    "Чтобы посчитать вершины и связи, прочитайте подграф глубины 1–3 "
                    "инструментом get_subgraph или count_graph с depth больше 0.")
        if (not absence_checked
                and needs_impurity_answer(self.user_request)
                and not has_composition_evidence(ledger.values())
                and ABSENCE_CLAIM.search(text)):
            # A single grade node does not prove the composition list is empty.
            # Report the limit instead of a negative claim the data cannot support.
            self.trace.add("answer_guard", reason="absence_without_composition")
            text = ("Числовые доли компонентов из IACPaaS не прочитаны, поэтому подтвердить "
                    "наличие или отсутствие примесей нельзя.\n\n"
                    "Прочитан только узел записи, а не ветка «Объемные доли компонентов». "
                    "Для состава используйте analyze_gas_composition по «Базе технологических газов»: "
                    "он разбирает вложенные доли и возвращает ссылки на конкретные значения.")
        # The next turn must see what was actually answered. Without this a
        # follow-up like «удвой список» has no list to work with.
        self.record_answer(text)
        self.last_grounding = audit_answer(text, ledger, self.evidence)
        self.last_answer_text = text
        sources = self.last_grounding["sources"]
        records = {record for source in sources if (record := wire_record(source))}
        if len(records) == 1:
            selection = records.pop()
            if selection != self.wire_selection:
                self.wire_selection, self.wire_measurement = selection, None
            measurement = cited_wire_measurement(sources)
            if measurement and not (ANSWER_TRANSFORM.search(self.user_request)
                                    or needs_wire_scale(self.user_request)):
                self.wire_measurement = measurement
        elif records or any(source.get("export_sha256") for source in sources):
            self.wire_selection = self.wire_measurement = None
        self.answer_reads.append({"question": self.user_request,
                                  "reads": self.verification_reads(sources)})
        self.last_answer_index = self.answer_index_offset + len(self.answer_reads)
        self.trace.add("answer_grounding", **self.last_grounding)
        self.trace.add("assistant", text=text)
        return text

    def request_completion(self, instruction):
        # Recovery must retain the actual task, rather than replace it with a generic search.
        self.model.add_user(instruction + "\n\nИсходный вопрос пользователя:\n" + self.user_request)

    def citation_feedback(self, text, evidence):
        ledger = self.evidence if evidence is None else evidence
        audit = audit_answer(text, ledger, self.evidence)
        if not audit["invalid_citations"]:
            return None
        self.trace.add("answer_repair", invalid_citations=audit["invalid_citations"],
                       historical_citations=audit["historical_citations"])
        invalid = ", ".join(audit["invalid_citations"][:20])
        available = ", ".join(sorted(ledger)[:80]) or "нет"
        return (f"Исправь ответ: ссылки {invalid} не подтверждены для текущего вопроса. "
                "Ссылки из истории требуют повторного чтения соответствующего источника. "
                "При изменении данных используй новые значения и новые ссылки. "
                "Не удаляй ссылки, сохраняя неподтверждённые утверждения. "
                "Если составы ещё не прочитаны, получи их через analyze_gas_composition "
                "или подходящий поиск по конкретным компонентам вопроса. "
                f"Подтверждённые ссылки текущего вопроса: {available}.")

    async def model_step(self, tools, *, allow_replay=True, **position):
        definitions = []
        for tool in tools:
            if tool.get("name") in {"get_subgraph", "count_graph"}:
                schema = tool["inputSchema"]
                properties = {**schema["properties"], "start": {"type": "string", "enum": [""], "default": ""}}
                tool = {**tool, "inputSchema": {**schema, "properties": properties},
                        "description": "Read/count from the resource root with start=''. "
                                       "For a found record use read_export_node if available; "
                                       "for gas compositions use analyze_gas_composition. " + tool.get("description", "")}
            if tool.get("name") in READ_ONLY_TOOLS - DISCOVERY_TOOLS and self.known_paths:
                schema = tool["inputSchema"]
                properties = {**schema["properties"]}
                properties["path"] = {**properties["path"], "enum": sorted(self.known_paths)}
                tool = {**tool, "inputSchema": {**schema, "properties": properties}}
            definitions.append(tool)
        if self.replay is not None and allow_replay and not self.write_in_turn:
            turn, replayed = await self.replay.step(self.model, definitions)
            position["replayed"] = replayed
        else:
            turn = await self.model.step(definitions)
        self.write_in_turn |= any(call.name in WRITE_TOOLS for call in turn.calls)
        self.trace.add("model_turn", tool_calls=len(turn.calls), **position)
        return turn

    async def transform_answer(self, question):
        previous = self.last_answer_text
        sources = {row["evidence_id"]: row for row in (self.last_grounding or {}).get("sources", [])}
        if not previous:
            return self.finish("Уточните, какой результат нужно преобразовать.", {})
        self.model.history[-1]["content"] = (
            f"{question}\n\nПримени команду к последнему ответу, приведённому ниже. "
            "Это исходный текст для преобразования. Если в нём нет нужного значения, запроси уточнение. "
            "При использовании данных IACPaaS сохраняй их ссылки из этого ответа.\n\n"
            f"Последний ответ:\n{previous}"
        )
        for attempt in range(2):
            turn = await self.model_step([], allow_replay=False, round=attempt + 1)
            for call in turn.calls:
                self.model.add_result(call, failure("READ_FINISHED", "Преобразуется ответ диалога.",
                                                    "Примените команду к указанному ответу."))
            if not turn.calls and turn.text.strip():
                audit = audit_answer(turn.text, sources)
                if not audit["invalid_citations"] and (not sources or audit["sources"]):
                    return self.finish(turn.text, sources)
            if attempt == 0:
                self.request_completion("Используй только последний ответ и ссылки из него. "
                                        "Старые результаты относятся к предыдущим шагам диалога.")
        return self.finish("Уточните, какое значение или какую часть последнего ответа нужно преобразовать.", {})

    async def interpret_wire_calculation(self, question):
        """Ask the model for the operation only; grade and numeric data stay in the agent."""
        history = self.model.history
        previous = history.copy()
        history[:] = [{
            "role": "system",
            "content": ('Разбери пользовательскую команду для одного значения или диапазона процентного состава. '
                        'Учти опечатки. Не вычисляй результат. Верни только объект JSON '
                        'с полями operation (multiply или divide), factor (число), symbol (символ элемента или null). '
                        'Если операция, множитель или элемент неоднозначны либо запрошено несколько элементов, '
                        'верни null. Для отрицаний и вопросов о возможности расчёта тоже верни null. '
                        'Отсутствие названия элемента означает symbol=null.'),
        }]
        try:
            self.model.add_user(question)
            turn = await self.model_step([], allow_replay=False, stage="wire_calculation")
        except AgentError:
            return None
        finally:
            history[:] = previous
        if turn.calls:
            return None
        text = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", turn.text.strip())
        try:
            data = json.loads(text, parse_float=Decimal)
        except ValueError:
            return None
        if not isinstance(data, dict) or data.get("operation") not in ("multiply", "divide"):
            return None
        raw_factor = str(data.get("factor")).replace(",", ".")
        if not re.fullmatch(r"[+-]?\d{1,8}(?:\.\d{1,8})?", raw_factor):
            return None
        symbol = data.get("symbol")
        if symbol is not None and (not isinstance(symbol, str) or not re.fullmatch(r"[A-Za-z]{1,2}", symbol)):
            return None
        named = explicit_wire_elements(question)
        if len(named) > 1 or (named and symbol is not None and symbol.title() not in named):
            return None
        symbol = next(iter(named), symbol.title() if symbol else None)
        return WireCalculation(data["operation"], Decimal(raw_factor), symbol)

    async def transform_wire_measurement(self, calculation):
        if calculation.operation == "divide" and not calculation.factor:
            return self.finish("Для деления укажите число, отличное от нуля.", {})
        path, current_grade = self.wire_selection or (None, None)
        grade = calculation.grade or current_grade
        if grade is None:
            return self.finish("Укажите, для какой марки проволоки нужно выполнить расчёт.", {})
        same_grade = current_grade is not None and normalize(grade) == normalize(current_grade)
        if same_grade:
            grade = current_grade
        value = self.wire_measurement if same_grade else None
        if calculation.symbol and (value is None or value.symbol != calculation.symbol):
            self.wire_measurement = None
            if not {"list_inforesources", "search_inforesource", "read_export_node"} <= self.tools.keys():
                return self.finish("Для расчёта нужно прочитать элементный состав через MCP.", {})
            answer, evidence, value = await self.read_wire_component(grade, calculation.symbol, path if same_grade else None)
            self.evidence.update(evidence)
            if value is None:
                return self.finish(answer, evidence, absence_checked=True)
            value = replace(value, sources=tuple(evidence[row["evidence_id"]] for row in value.sources))
            _, grade = wire_record(value.sources[0])
        if value is None:
            return self.finish(f"Для марки **{grade}** сначала запросите содержание нужного элемента, "
                               "затем повторите расчёт.", {})
        result = value.scale(calculation)
        operator = "÷" if calculation.operation == "divide" else "×"
        evidence = {row["evidence_id"]: row for row in value.sources}
        references = " ".join(f"[{ref}]" for ref in evidence)
        self.trace.add("wire_calculation", grade=grade, symbol=value.symbol, operation=calculation.operation,
                       factor=str(calculation.factor))
        answer = self.finish(f"**{grade}, {value.symbol}:** {value.display()} {operator} "
                             f"{format(calculation.factor, 'f').replace('.', ',')} → **{result.display()}**.\n\n"
                             f"Исходные значения из IACPaaS {references}. "
                             "Итог — расчёт по данным записи.", evidence)
        self.wire_measurement = result
        return answer

    async def list_current_fund(self):
        async def read_fund(parent):
            name = "list_fund_resources"
            arguments = {"parent": parent, "limit": 50}
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        root = await read_fund("")
        result = root
        if not root["ok"] and root["error"]["code"] == "UPSTREAM_ERROR":
            result = await read_fund("Загрузки")
        if not result["ok"]:
            if result is not root:
                return ("Не удалось прочитать корень «Моего Фонда» и папку «Загрузки»."
                        "\n\nПроверьте, открываются ли они под вашей учётной записью на сайте IACPaaS. "
                        "Подробности по обоим запросам есть в журнале вызовов.")
            error = result["error"]
            details = " ".join(filter(None, (error["message"], error.get("hint"))))
            return f"Не удалось получить список «Моего Фонда» ({error['code']}). {details}"

        data = result["data"]
        resources = data["resources"]
        lines = ["**Мой Фонд IACPaaS**"]
        if data["parent"]:
            lines.append(f"Прочитана папка «{data['parent']}». Корень фонда сейчас недоступен для чтения.")
        if resources:
            lines += ["", f"Ресурсов в ответе MCP — **{len(resources)}**.", ""]
            lines.extend(f"- {row['title']} (путь `{row['path']}`)" for row in resources)
        else:
            lines.extend(("", "В прочитанных папках ресурсов не найдено."))
        if data["truncated"]:
            lines.extend(("", "Список ограничен лимитом чтения MCP."))
        if data["skipped_folders"]:
            skipped = ", ".join(f"«{path}»" for path in data["skipped_folders"])
            lines.extend(("", f"Не удалось прочитать папки {skipped}."))
        lines.extend(("", "Источник — текущий вызов `list_fund_resources`."))
        return "\n".join(lines)

    async def describe_gas_class(self, base):
        """Answer one class-level composition question in code, without the model."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        result = await run("analyze_gas_composition", {"path": resource["path"], "base": base, "limit": 30})
        if not result["ok"]:
            error = result["error"]
            hint = error.get("hint") or ""
            return (f"Не удалось прочитать состав класса «{base}»: {error['message']} "
                    f"{hint}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        group = data["groups"][0]
        title = group["group"]["trail"][-1]
        if not group["records"]:
            return (f"В классе «{title}» не найдено записей с числовыми долями компонентов "
                    f"[{group['group']['evidence_id']}]. Записей без разобранного состава: "
                    f"{group['unranked_records']}. Утверждать отсутствие примесей по этому "
                    "результату нельзя.", evidence)
        lines = [f"**{title} — примеси**", "",
                 "Указаны компоненты с верхним или точным пределом; основной газ опущен.", ""]
        distinct = sorted({component for record in group["records"]
                           for share in record["shares"]
                           if share["components"] != [record["base"]]
                           for component in share["components"]})
        if distinct:
            lines += [f"Различных примесей в классе: **{len(distinct)}** — "
                      f"{', '.join(distinct)}.", ""]
        for record in group["records"]:
            name = record["record"]["trail"][-1]
            impurities = [share for share in record["shares"]
                          if share["components"] != [record["base"]]]
            if impurities:
                listed = "; ".join(
                    f"{', '.join(share['components'])} {share['relation']} {share['percent']} % "
                    f"[{share['evidence']['evidence_id']}]" for share in impurities)
                lines.append(f"- **{name}** [{record['record']['evidence_id']}] — {listed}")
            else:
                lines.append(f"- **{name}** [{record['record']['evidence_id']}] — "
                             "числовых пределов примесей не указано")
        lines += ["", source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def search_inside_resource(self, target, needle):
        """Search one catalog resource for a term, in code, with citations."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": target, "limit": 20})
        if not listing["ok"] or not listing["data"]["resources"]:
            return (f"В настроенном каталоге MCP нет ресурса по запросу «{target}». "
                    f"Уточните точное название из списка ресурсов.", {})
        resource = pick_catalog_resource(listing["data"]["resources"], self.user_request)
        result = await run("search_inforesource", {"path": resource["path"], "query": needle, "limit": 20})
        if not result["ok"]:
            error = result["error"]
            return (f"Поиск в «{resource['title']}» не удался: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        matches = data["matches"]
        if resource["title"] == WIRE_DATABASE and (entry := exact_wire_grade(data, needle)):
            self.follow_up = ("wire_grade", (resource["path"], entry["trail"][-1]))
        if not matches:
            ref = next(iter(evidence), None)
            marker = f" [{ref}]" if ref else ""
            return (f"В «{resource['title']}» на глубине {data['requested_depth']} не найдено "
                    f"совпадений с «{needle}»{marker}. Прочитано узлов: {data['scanned_nodes']}. "
                    f"Это ограничение прочитанного фрагмента, а не доказательство отсутствия.",
                    evidence)
        lines = [f"**«{resource['title']}» — совпадений с «{needle}»: {data['total_matches']}**", ""]
        for index, row in enumerate(matches, start=1):
            trail = " → ".join(row["trail"])
            lines.append(f"{index}. **{row['trail'][-1]}** [{row['evidence_id']}] — {trail}")
        if data["matches_truncated"]:
            lines += ["", f"Показаны первые {len(matches)} совпадений."]
        lines += ["", f"Прочитано узлов: {data['scanned_nodes']}, глубина {data['requested_depth']}.",
                  source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def run_wire_tool(self, name, arguments):
        result = await self.execute(Call(name, name, arguments))
        if result.get("ok"):
            self.calls_in_turn += 1
        self.trace.add("tool_call", name=name, arguments=arguments, result=result)
        return result

    async def wire_resource_path(self):
        listing = await self.run_wire_tool("list_inforesources", {"query": WIRE_DATABASE})
        if not listing["ok"]:
            return None, listing["error"]["message"]
        resources = [row for row in listing["data"]["resources"] if row["title"] == WIRE_DATABASE]
        if len(resources) != 1:
            return None, f"В каталоге MCP нужен однозначный ресурс «{WIRE_DATABASE}»."
        return resources[0]["path"], None

    async def read_wire_component(self, grade, symbol, path):
        if path is None:
            path, error = await self.wire_resource_path()
            if error:
                return error, {}, None
        search = await self.run_wire_tool("search_inforesource", {"path": path, "query": grade, "depth": 10})
        if not search["ok"]:
            return search["error"]["message"], {}, None
        data = search["data"]
        evidence = {row["evidence_id"]: row for row in collect_evidence(data)}
        entry = exact_wire_grade(data, grade)
        if entry is None:
            return f"В прочитанном фрагменте не удалось однозначно найти марку «{grade}».", evidence, None

        grade = entry["trail"][-1]
        self.follow_up = ("wire_grade", (path, grade))
        if symbol is None:
            return f"Выбрана проволока **{grade}** [{entry['evidence_id']}].", evidence, None
        result = await self.run_wire_tool("read_export_node", {
            "path": path, "pointer": entry["pointer"], "export_sha256": data["export_sha256"],
            "depth": data["requested_depth"], "levels": 6, "max_nodes": 200,
        })
        if not result["ok"]:
            return f"Не удалось прочитать состав марки «{grade}». {result['error']['message']}", evidence, None
        report = result["data"]
        evidence.update({row["evidence_id"]: row for row in collect_evidence(report)})
        value = read_component(report, symbol)
        if value is None:
            return (f"В прочитанном составе марки **{grade}** не удалось подтвердить "
                    f"содержание {symbol} [{entry['evidence_id']}].", evidence, None)
        source = "живой API IACPaaS" if report["source"] == "live_api" else "локальный снимок IACPaaS"
        return (f"В марке **{grade}** содержание **{symbol}** — {format_component(value)}.\n\n"
                f"Источник — «{WIRE_DATABASE}», {source}."), evidence, value

    async def select_wire_component(self, symbol, other):
        path, error = await self.wire_resource_path()
        if error:
            return error, {}
        search = await self.run_wire_tool("search_inforesource", {
            "path": path, "query": symbol, "depth": 10, "limit": 30,
        })
        if not search["ok"]:
            return search["error"]["message"], {}
        data = search["data"]
        excluded = self.wire_selection if other else None
        candidates = {}
        seen = set()
        for row in data["matches"]:
            trail = row["trail"]
            if len(trail) != 6 or trail[3] != "Элементный состав" or not is_component(row, symbol):
                continue
            record = (path, trail[2])
            if record != excluded and record not in seen:
                candidates[row["evidence_id"]] = row
                seen.add(record)
            if len(candidates) == 6:
                break
        if not candidates:
            return f"В просмотренных совпадениях «{WIRE_DATABASE}» нет подходящей записи {symbol} в процентах.", {}

        options = {str(index): row for index, row in enumerate(candidates.values(), 1)}
        choices = "\n".join(f"{number}. {row['trail'][2]}" for number, row in options.items())
        # Selection is a short model task. Keep transient instructions and options
        # out of the conversation used for the next follow-up.
        history = self.model.history
        previous = history.copy()
        instruction = {
            "role": "system",
            "content": "Выбери одну марку из списка. Ответь одним числом — номером выбранной строки.",
        }
        entry = None
        try:
            for attempt in range(2):
                history[:] = [instruction]
                self.model.add_user(f"Найденные марки проволоки с {symbol}:\n{choices}\n\nНомер одной марки из списка:")
                turn = await self.model_step([], allow_replay=False, stage="wire_selection", attempt=attempt + 1)
                if not turn.calls:
                    choice = turn.text.strip().strip("`[]«»\"* .")
                    entry = options.get(choice)
                    if entry is None:
                        entry = next((row for row in options.values()
                                      if normalize(row["trail"][2]) == normalize(choice)), None)
                    if entry is not None:
                        break
        finally:
            history[:] = previous
        if entry is None:
            return "Модель не выбрала подтверждённую марку из найденных записей. Повторите запрос.", {}
        grade = entry["trail"][2]
        self.trace.add("wire_selection", evidence_id=entry["evidence_id"], grade=grade)
        result = await self.run_wire_tool("read_export_node", {
            "path": path, "pointer": entry["pointer"], "export_sha256": data["export_sha256"],
            "depth": data["requested_depth"], "levels": 3, "max_nodes": 30,
        })
        if not result["ok"]:
            return f"Не удалось прочитать состав марки «{grade}». {result['error']['message']}", {}
        report = result["data"]
        evidence = {row["evidence_id"]: row for row in collect_evidence(report)}
        selected_ref = report["selected"]["evidence_id"]
        self.follow_up = ("wire_grade", (path, grade))
        value = read_component(report, symbol)
        if value is None:
            return (f"Выбрана марка **{grade}** [{selected_ref}]. "
                    f"В прочитанном узле не удалось подтвердить числовое содержание {symbol}.", evidence)
        return (f"В марке **{grade}** [{selected_ref}] содержание **{symbol}** — {format_component(value)}.\n\n"
                f"{source_footer(report['resource'], report)}", evidence)

    async def find_catalog_rows(self, run, target, limit=20, tries=3):
        """Search the catalog for a title phrase, merging inflected variants.

        One query is not enough: «Базы свойств материалов» matches only the
        ontology copy, so the plain base appears only under a shorter query.
        Returns (rows, evidence, total) where evidence already covers every row
        of every query, so a merged list can never cite a row it did not read.
        """
        collected, seen, evidence, total = [], set(), {}, 0
        queries = []
        for query in [target, *resource_query_candidates(target)]:
            if query not in queries:
                queries.append(query)
        for query in queries[:tries]:
            result = await run("list_inforesources", {"query": query, "limit": limit})
            if not result["ok"]:
                return None, None, result
            data = result["data"]
            total = max(total, data.get("total_matches", len(data.get("resources") or [])))
            evidence.update({item["evidence_id"]: item for item in collect_evidence(data)})
            for row in data["resources"]:
                if row["path"] not in seen:
                    seen.add(row["path"])
                    collected.append(row)
        return collected, evidence, total

    async def lookup_resource(self, term):
        """Answer «найди базу по металлам» from the catalog, in code.

        One search call; the rows are the evidence, so the answer cannot invent
        a title that the catalog does not contain.
        """
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        rows, evidence, total = await self.find_catalog_rows(run, term)
        if rows is None:
            error = (total or {}).get("error") or {}
            return (f"Поиск по каталогу не удался: {error.get('message', 'нет ответа')} "
                    f"{(error.get('hint') or '')}".strip(), {})
        term_used = term
        if not rows:
            return (f"В настроенном каталоге MCP нет ресурса по запросу «{term}». "
                    f"Проверено {total} совпадений по названию и пути. "
                    f"Уточните название: «Покажи все базы» выводит полный список.", evidence)
        picked = pick_catalog_resource(rows, term_used)
        ref = next((ref for ref, item in evidence.items()
                    if item["fields"].get("path") == picked.get("path")), None)
        marker = f" [{ref}]" if ref else ""
        ident = f", id {picked['resource_id']}" if picked.get("resource_id") else ""
        lines = [f"**Найден ресурс: «{picked['title']}»**{marker}", "",
                 f"Путь: `{picked['path']}`{ident}."]
        if len(rows) > 1:
            others = "; ".join(f"«{row['title']}»" for row in rows if row["path"] != picked["path"])
            lines += ["", f"По запросу также подходят: {others}. Уточните название, если нужен другой."]
        lines += ["", "Это настроенный каталог MCP. Содержимое ресурса читается отдельно: "
                      f"«Прочитай корень «{picked['title']}»» или «Сколько вершин в «{picked['title']}»?»."]
        return "\n".join(lines), evidence

    async def explain_fund_folder(self, folder):
        """Explain a fund folder request: the contents need a web session.

        The folder name still comes from the question, but no contents are
        invented. If a listing tool is available, its actual error is reported.
        """
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        label = f"«{folder}»" if folder else "корня «Моего Фонда»"
        if "list_fund_resources" not in self.tools:
            return (f"Содержимое {label} находится в «Моём Фонде» IACPaaS, а этот сервер "
                    f"запущен без веб-сессии фонда. Запустите HTTP MCP с "
                    f"`--login --fund-login` и повторите вопрос.", {})
        result = await run("list_fund_resources", {"parent": folder, "limit": 50})
        if not result["ok"]:
            error = result["error"]
            details = " ".join(filter(None, (error["message"], error.get("hint"))))
            return (f"Не удалось прочитать {label} ({error['code']}). {details} "
                    f"Нужен запуск HTTP MCP с `--login --fund-login`; пароль вводится "
                    f"в терминале, не в чате.", {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        rows = data["resources"]
        if not rows:
            return (f"В папке {label} ресурсов не найдено "
                    f"[{next(iter(evidence), '')}]. Список относится к прочитанной папке фонда.",
                    evidence)
        lines = [f"**Мой Фонд — {label}**", ""]
        for row in rows:
            ref = next((ref for ref, item in evidence.items()
                        if item["fields"].get("path") == row.get("path")), None)
            marker = f" [{ref}]" if ref else ""
            lines.append(f"- {row['title']} — путь `{row['path']}`{marker}")
        if data["truncated"]:
            lines += ["", "Список ограничен лимитом чтения MCP."]
        lines += ["", "Источник — текущий вызов `list_fund_resources`."]
        return "\n".join(lines), evidence

    async def list_first_records(self, count, target):
        """List the first N child records of a resource at depth 1, in code.

        The export's root children are the resource's top-level records. The
        answer names the actual number read, never a truncated count.
        """
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        rows, evidence, total = await self.find_catalog_rows(run, target)
        if rows is None:
            error = (total or {}).get("error") or {}
            return (f"Не удалось найти ресурс: {error.get('message', 'нет ответа')} "
                    f"{(error.get('hint') or '')}".strip(), {})
        if not rows:
            return (f"В настроенном каталоге MCP нет ресурса по запросу «{target}». "
                    f"«Покажи все базы» выводит полный список.", evidence)
        resource = pick_catalog_resource(rows, self.user_request)
        result = await run("get_subgraph", {"path": resource["path"], "depth": 1, "max_nodes": 200})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать «{resource['title']}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence.update({item["evidence_id"]: item for item in collect_evidence(data)})
        children = (data.get("root") or {}).get("successors") or []
        root_ref = next(iter(evidence), None)
        marker = f" [{root_ref}]" if root_ref else ""
        if not children:
            return (f"У корня «{resource['title']}» в прочитанном фрагменте нет дочерних "
                    f"записей{marker}. Это ограничение глубины 1, а не доказательство "
                    f"отсутствия вложенных веток.", evidence)
        shown = children[:count]
        lines = [f"**{resource['title']} — первые {len(shown)} из {len(children)} "
                 f"записей верхнего уровня**{marker}", ""]
        for index, child in enumerate(shown, start=1):
            name = child.get("name") or child.get("value") or child.get("link") or "(без названия)"
            lines.append(f"{index}. **{name}**")
        if len(children) > len(shown):
            lines += ["", f"На глубине 1 прочитано {len(children)} записей верхнего уровня; "
                          f"показаны первые {len(shown)}."]
        lines += ["", "Это дочерние узлы корня, а не все записи вложенных веток. "
                      "Для полного перечня увеличьте глубину до 2–3.",
                  source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def list_root_children(self, what, target):
        """List the immediate children of a named resource's root, in code.

        «Перечисли классы под корнем Базы …» must read depth 1 of that exact
        resource. Each child is cited by the pointer it occupies in the export,
        so the list cannot come from a model's memory.
        """
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        rows, listing, total = await self.find_catalog_rows(run, target)
        if rows is None:
            error = (total or {}).get("error") or {}
            return (f"Не удалось найти ресурс: {error.get('message', 'нет ответа')} "
                    f"{(error.get('hint') or '')}".strip(), listing or {})
        if not rows:
            return (f"В настроенном каталоге MCP нет ресурса по запросу «{target}». "
                    f"«Покажи все базы» выводит полный список.", listing)
        resource = pick_catalog_resource(rows, self.user_request)
        result = await run("get_subgraph", {"path": resource["path"], "depth": 1, "max_nodes": 200})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать «{resource['title']}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), listing)
        data = result["data"]
        listing.update({item["evidence_id"]: item for item in collect_evidence(data)})
        children = (data.get("root") or {}).get("successors") or []
        root_ref = next(iter(listing), None)
        if not children:
            marker = f" [{root_ref}]" if root_ref else ""
            return (f"У корня «{resource['title']}» на глубине 1 нет дочерних узлов{marker}. "
                    f"Это ограничение прочитанной глубины, а не доказательство пустого ресурса.",
                    listing)
        lines = [f"**{resource['title']} — {what} под корнем: {len(children)}**", ""]
        for index, child in enumerate(children, start=1):
            name = child.get("name") or child.get("value") or child.get("link") or "(без названия)"
            meta = child.get("meta")
            suffix = f" — {meta}" if meta else ""
            lines.append(f"{index}. **{name}**{suffix}")
        lines += ["", f"Прочитана глубина {data.get('requested_depth', 1)}; перечислены "
                      "только непосредственные потомки корня, без вложенных веток.",
                  source_footer(resource, data)]
        if root_ref:
            lines.append("")
            lines.append(f"Корень прочитанного фрагмента: [{root_ref}] "
                         f"{' → '.join([resource['title']])}.")
        return "\n".join(lines), listing

    async def explain_percent_ranking(self, target):
        """Say which numeric percentages a resource actually contains, in code."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        rows, evidence, total = await self.find_catalog_rows(run, target)
        if rows is None:
            error = (total or {}).get("error") or {}
            return (f"Не удалось найти ресурс: {error.get('message', 'нет ответа')} "
                    f"{(error.get('hint') or '')}".strip(), {})
        if not rows:
            return (f"В настроенном каталоге MCP нет ресурса по запросу «{target}». "
                    f"«Покажи все базы» выводит полный список.", evidence)
        resource = pick_catalog_resource(rows, self.user_request)
        result = await run("get_subgraph", {"path": resource["path"], "depth": 3, "max_nodes": 200})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать «{resource['title']}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), evidence)
        data = result["data"]
        evidence.update({item["evidence_id"]: item for item in collect_evidence(data)})
        ref = next(iter(evidence), None)
        marker = f" [{ref}]" if ref else ""

        nodes, stack = [], [data.get("root") or {}]
        while stack and len(nodes) < 5000:
            node = stack.pop()
            nodes.append(node)
            stack.extend(node.get("successors") or [])
        numeric = [node for node in nodes
                   if re.search(r"\d", str(node.get("value") or ""))
                   and "%" in str(node.get("valtype") or node.get("value") or "")]
        if data.get("root", {}).get("successors_truncated"):
            truncated = " Часть потомков не прочитана."
        else:
            truncated = ""
        if not numeric:
            return (f"В «{resource['title']}» на глубине 3 не найдено чисел с единицей "
                    f"процента{marker}: прочитано {len(nodes)} узлов, из них 0 с долей в "
                    f"процентах.{truncated} Ранжировать по проценту не по чему, и угадывать "
                    f"процент нельзя. Укажите ветку состава, например «Объёмные доли "
                    f"компонентов», или точный компонент.", evidence)
        lines = [f"**{resource['title']} — числа с процентами на глубине 3**{marker}", ""]
        for node in numeric[:15]:
            name = node.get("name") or node.get("value") or "(без названия)"
            lines.append(f"- **{name}** — {node.get('value')}")
        lines += ["", f"Таких значений: {len(numeric)} из {len(nodes)} прочитанных узлов. "
                      "Для рейтинга нужен точный путь к доле: назовите компонент и ветку состава.",
                  source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def list_catalog(self):
        """List the configured catalog from one local call, no model choice."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        result = await run("list_inforesources", {"query": "", "limit": 50})
        if not result["ok"]:
            return result["error"]["message"], {}
        data = result["data"]
        resources = data["resources"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        if not resources:
            return "В настроенном каталоге MCP нет ни одного ресурса.", evidence
        lines = [f"**Каталог IACPaaS — ресурсов: {data['total_matches']}**", ""]
        for row in resources:
            ident = f", id {row['resource_id']}" if row.get("resource_id") else ""
            # Each row is its own witness, not one shared id for the whole list.
            ref = next((ref for ref, item in evidence.items()
                        if item["fields"].get("path") == row.get("path")), None)
            marker = f" [{ref}]" if ref else ""
            lines.append(f"- **{row['title']}**{ident} — путь `{row['path']}`{marker}")
        if data["truncated"]:
            lines += ["", f"Показаны первые {len(resources)} из {data['total_matches']}."]
        else:
            lines += ["", "Показаны все ресурсы настроенного каталога."]
        lines += ["", "Это локальный настроенный каталог MCP, а не живой список «Моего Фонда». "
                      "Для фонда нужен вход с --login --fund-login."]
        return "\n".join(lines), evidence

    async def refuse_catalog_size(self):
        """Refuse «какой ресурс самый большой» with the listing as proof."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        result = await run("list_inforesources", {"query": "", "limit": 50})
        if not result["ok"]:
            return result["error"]["message"], {}
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        refs = " ".join(f"[{ref}]" for ref in list(evidence)[:3])
        lines = ["Настроенный каталог MCP не отдаёт размер ресурса: в ответе "
                 "list_inforesources есть только название, путь и идентификатор. "
                 f"Поэтому назвать «самый большой» по этим данным нельзя. {refs}".strip(), "",
                 f"В каталоге {data['total_matches']} ресурсов; ни у одного нет поля размера.", ""]
        sample = data["resources"][0]
        lines.append(f"Сравнить размеры можно по графу: вопрос «Сколько вершин в ресурсе "
                     f"«{sample['title']}»?» читает подграф и возвращает число вершин и связей.")
        return "\n".join(lines), evidence

    async def count_catalog(self):
        """Count configured catalog resources exactly, including truncation."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        result = await run("list_inforesources", {"query": "", "limit": 50})
        if not result["ok"]:
            return result["error"]["message"], {}
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        total = data["total_matches"]
        if not evidence:
            return (f"**Ресурсов в настроенном каталоге MCP: {total}**\n\n"
                    f"API вернул {len(data['resources'])} записей; это локальный каталог MCP.",
                    evidence)
        lines = [f"**Ресурсов в настроенном каталоге MCP: {total}**", "",
                 f"API вернул {len(data['resources'])} записей; поле total_matches — {total}.", ""]
        for row in data["resources"]:
            ref = next((ref for ref, item in evidence.items()
                        if item["fields"].get("path") == row.get("path")), None)
            marker = f" [{ref}]" if ref else ""
            lines.append(f"- {row['title']}{marker}")
        lines += ["", "Это локальный настроенный каталог MCP, а не живой список «Моего Фонда»."]
        return "\n".join(lines), evidence

    async def find_cleanest_gas(self, bases, ascending=False):
        """Rank classes by the declared lower bound of the main gas.

        ascending=True answers «самый грязный» as the lowest declared bound and
        says plainly that this is not a claim of actual impurity.
        """
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        result = await run("analyze_gas_composition",
                           {"path": resource["path"], "base": "*", "compare_with": "", "limit": 30})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать составы «{resource['title']}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        # The question yields ontology base names («аргона»), while a class record
        # stores a chemical symbol («Ar»); both spellings must match.
        wanted = {component_symbol(base) or base for base in (bases or [])}

        def class_symbol(group):
            for record in group["records"]:
                return record["base"]
            return None

        rows = []
        for group in data["groups"]:
            if wanted and class_symbol(group) not in wanted:
                continue
            for record in group["records"]:
                main = [share for share in record["shares"]
                        if share["components"] == [record["base"]]]
                if not main:
                    continue
                try:
                    value = Decimal(main[0]["percent"])
                except (InvalidOperation, KeyError):
                    continue
                rows.append((value, group, record, main[0]))
        if not rows:
            return (f"В «{resource['title']}» не найдено записей с числовой долей основного газа. "
                    f"Сравнивать чистоту не по чему.", evidence)
        rows.sort(key=lambda row: (row[0] if ascending else -row[0],
                                   row[1]["group"]["trail"][-1]))
        best = rows[0]
        if ascending:
            if len(rows) == 1:
                head = (f"**Чистота: «{best[2]['record']['trail'][-1]}»** "
                        f"[{best[2]['record']['evidence_id']}] — {best[2]['base']} "
                        f"{best[3]['relation']} {best[3]['percent']} % "
                        f"[{best[3]['evidence']['evidence_id']}].")
            else:
                head = (f"**Самая низкая заявленная нижняя граница — "
                        f"«{best[2]['record']['trail'][-1]}»** "
                        f"[{best[2]['record']['evidence_id']}]: {best[2]['base']} "
                        f"{best[3]['relation']} {best[3]['percent']} % "
                        f"[{best[3]['evidence']['evidence_id']}] "
                        f"(класс «{best[1]['group']['trail'][-1]}»).")
        elif len(rows) == 1:
            head = (f"**Чистота: «{best[2]['record']['trail'][-1]}»** "
                    f"[{best[2]['record']['evidence_id']}] — {best[2]['base']} "
                    f"{best[3]['relation']} {best[3]['percent']} % "
                    f"[{best[3]['evidence']['evidence_id']}].")
        else:
            head = (f"**Самый чистый по заявленной нижней границе — «{best[2]['record']['trail'][-1]}»** "
                    f"[{best[2]['record']['evidence_id']}]: {best[2]['base']} "
                    f"{best[3]['relation']} {best[3]['percent']} % "
                    f"[{best[3]['evidence']['evidence_id']}] "
                    f"(класс «{best[1]['group']['trail'][-1]}»).")
        lines = [head, "", "Сравнение по нижней границе основного газа:"]
        for value, group, record, share in rows[:12]:
            lines.append(f"- **{record['record']['trail'][-1]}** "
                         f"[{record['record']['evidence_id']}] — {record['base']} "
                         f"{share['relation']} {share['percent']} % "
                         f"[{share['evidence']['evidence_id']}]")
        if ascending:
            lines += ["", "Это не значит, что газ «грязный»: сравниваются только заявленные "
                          "нижние границы, фактическая доля может быть выше, а записи без "
                          "числовой доли в сравнение не входят."]
        else:
            lines += ["", "Предел «≥» — нижняя граница: фактическая доля может быть выше. "
                          "Записи без числовой доли в сравнение не входят."]
        lines.append(source_footer(resource, data))
        return "\n".join(lines), evidence

    async def find_gas_cleaner_than(self, base):
        """Answer «Есть ли газы чище гелия?» by scanning every class, in code."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        result = await run("analyze_gas_composition",
                           {"path": resource["path"], "base": "*", "compare_with": "", "limit": 30})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать составы «{resource['title']}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        target_symbol = component_symbol(base) or base

        rows = []
        for group in data["groups"]:
            for record in group["records"]:
                main = [share for share in record["shares"]
                        if share["components"] == [record["base"]]]
                if not main:
                    continue
                try:
                    value = Decimal(main[0]["percent"])
                except (InvalidOperation, KeyError):
                    continue
                rows.append((value, group, record, main[0]))

        def best_of(symbol):
            mine = [row for row in rows if (component_symbol(row[2]["base"]) or row[2]["base"]) == symbol]
            return max(mine, key=lambda row: row[0]) if mine else None

        reference = best_of(target_symbol)
        if reference is None:
            return (f"В «{resource['title']}» не найдено записи «{base}» с числовой долей "
                    f"основного газа, поэтому сравнивать не с чем.", evidence)
        others = [row for row in rows
                  if (component_symbol(row[2]["base"]) or row[2]["base"]) != target_symbol
                  and row[0] >= reference[0]]
        others.sort(key=lambda row: (-row[0], row[1]["group"]["trail"][-1]))
        ref_record, ref_share = reference[2], reference[3]
        head = (f"**Опорная запись — «{ref_record['record']['trail'][-1]}»** "
                f"[{ref_record['record']['evidence_id']}]: {ref_record['base']} "
                f"{ref_share['relation']} {ref_share['percent']} % "
                f"[{ref_share['evidence']['evidence_id']}].")
        if not others:
            lines = [head, "", "Ни одна другая разобранная марка не имеет заявленной нижней "
                               "границы выше или равной этой. Это значит только, что таких "
                               "записей в прочитанном экспорте нет: предел «≥» — нижняя граница, "
                               "а записи без числовой доли не сравнивались."]
        else:
            lines = [head, "", "**Не ниже этой границы:**", ""]
            for value, group, record, share in others[:12]:
                lines.append(f"- **{record['record']['trail'][-1]}** "
                             f"[{record['record']['evidence_id']}] — {record['base']} "
                             f"{share['relation']} {share['percent']} % "
                             f"[{share['evidence']['evidence_id']}]")
            lines += ["", "Сравниваются только заявленные нижние границы; фактическая доля может "
                          "быть выше, а записи без числовой доли в сравнение не входят."]
        lines.append(source_footer(resource, data))
        return "\n".join(lines), evidence

    async def find_gases_with_impurities(self, symbols, exclude=False):
        """List gas classes whose grades contain every named impurity.

        The subject is «газы» as a whole, so all classes are scanned in one
        analyze_gas_composition call (base=*) instead of one export per class.
        With exclude=True the complement is listed: classes where the symbol is
        not documented, never a claim that the gas physically lacks it.
        """
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        requested = ",".join(symbols)
        query = ("!" + requested) if exclude else requested
        result = await run("analyze_gas_composition",
                           {"path": resource["path"], "base": "*", "compare_with": query, "limit": 30})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось проверить примеси {requested}: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        groups = data["groups"]
        label = " и ".join(f"«{component_display(symbol)}»" for symbol in symbols)
        if exclude:
            absent = [group for group in groups if group["matched_records"] == 0]
            present = [group for group in groups if group["matched_records"]]
            if not absent:
                return (f"Во всех прочитанных классах «{resource['title']}» примесь {label} "
                        f"указана хотя бы в одной марке. Это прочитанный экспорт, а не "
                        f"утверждение о физических свойствах газов.", evidence)
            lines = [f"**Классы, где примесь {label} не указана в прочитанных марках "
                     f"({len(absent)})**", ""]
            for group in absent:
                lines.append(f"- **{group['group']['trail'][-1]}** "
                             f"[{group['group']['evidence_id']}] — ни в одной разобранной марке "
                             f"примесь не указана")
            if present:
                lines += ["", "Примесь указана в классах: " + ", ".join(
                    f"«{group['group']['trail'][-1]}»" for group in present) + "."]
            lines += ["", "Это означает «в прочитанном экспорте не указана», а не «в газе нет примеси»: "
                          "пустая карточка тоже даёт молчание.",
                      source_footer(resource, data)]
            return "\n".join(lines), evidence
        if not groups:
            return (f"В «{resource['title']}» нет разобранной записи, где одновременно указаны "
                    f"примеси {label}. Это ограничение прочитанного экспорта, а не доказательство "
                    f"отсутствия таких газов в природе.", evidence)
        lines = [f"**Газы, в составе марок которых есть примеси {label}**", ""]
        for group in groups:
            witness = group["records"][0]
            listed = "; ".join(
                f"{', '.join(share['components'])} {share['relation']} {share['percent']} % "
                f"[{share['evidence']['evidence_id']}]" for share in witness["shares"])
            lines.append(f"- **{group['group']['trail'][-1]}** [{group['group']['evidence_id']}] — "
                         f"марок с такой примесью: {group['matched_records']}; пример: "
                         f"«{witness['record']['trail'][-1]}» [{witness['record']['evidence_id']}], {listed}")
        lines += ["", "Указаны только классы, где совпали все названные примеси. "
                      "Основной газ класса в примеси не засчитывается.",
                  source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def list_gas_classes(self):
        """List monogas classes and gas-mix classes from one export."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        result = await run("analyze_gas_composition",
                           {"path": resource["path"], "base": "*", "compare_with": "", "limit": 30})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать классы «{resource['title']}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        groups = data["groups"]
        if not groups:
            return f"В «{resource['title']}» классы газов не найдены.", evidence
        lines = [f"**{resource['title']} — классы газов ({len(groups)})**", ""]
        total = 0
        for group in groups:
            total += group["matched_records"] + group["unranked_records"]
            lines.append(f"- **{group['group']['trail'][-1]}** [{group['group']['evidence_id']}] — "
                         f"записей: {group['matched_records'] + group['unranked_records']}")
        lines += ["", f"Всего записей в этих классах: **{total}**.",
                  source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def count_all_gas_grades(self):
        """Count every grade in every monogas class using one export."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        result = await run("analyze_gas_composition",
                           {"path": resource["path"], "base": "*", "compare_with": "", "limit": 30})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать классы «{resource['title']}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        groups = data["groups"]
        total = sum(group["matched_records"] for group in groups)
        unranked = sum(group["unranked_records"] for group in groups)
        lines = [f"**{resource['title']} — марок с разобранным составом: {total}**", "",
                 f"Классов: {len(groups)}. Записей без разобранного числового состава: {unranked}.", ""]
        for group in groups:
            lines.append(f"- {group['group']['trail'][-1]} [{group['group']['evidence_id']}] — "
                         f"{group['matched_records']}")
        lines += ["", "Считаются только записи с числовыми долями компонентов; "
                      "поэтому сумма может быть меньше числа всех записей в базе.",
                  source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def count_gas_grades_for(self, bases, list_grades=False):
        """Count grades of each named class from one export per class, in code.

        list_grades=True answers the bare follow-up «Какие?»: the same classes are
        re-read and each grade is listed with its own citation, so the follow-up
        never relies on remembered text.
        """
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        evidence, blocks, total = {}, [], 0
        for base in bases:
            result = await run("analyze_gas_composition", {"path": resource["path"], "base": base, "limit": 30})
            if not result["ok"]:
                error = result["error"]
                blocks.append(f"- **{base}** — не удалось прочитать: {error['message']}")
                continue
            data = result["data"]
            evidence.update({item["evidence_id"]: item for item in collect_evidence(data)})
            group = data["groups"][0]
            count = group["matched_records"]
            total += count
            note = (f"; записей без разобранного состава: {group['unranked_records']}"
                    if group["unranked_records"] else "")
            blocks.append(f"- **{group['group']['trail'][-1]}** "
                          f"[{group['group']['evidence_id']}] — марок: {count}{note}")
            if list_grades:
                blocks.append("")
                blocks.extend(f"  - {record['record']['trail'][-1]} "
                              f"[{record['record']['evidence_id']}]"
                              for record in group["records"])
                blocks.append("")
        if list_grades:
            blocks = blocks[:-1] if blocks and blocks[-1] == "" else blocks
            lines = [f"**Марки названных классов — всего {total}**", "", *blocks, "",
                     "Показаны только записи с числовыми долями компонентов.",
                     source_footer(resource, data)]
            return "\n".join(lines), evidence
        lines = [f"**Марок с разобранным составом: {total}**", "", *blocks, "",
                 "Считаются только записи с числовыми долями компонентов.",
                 source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def describe_gas_grade(self, base, grade):
        """Answer «какой процент … в марке …» from one class export, in code."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        result = await run("analyze_gas_composition", {"path": resource["path"], "base": base, "limit": 30})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать состав класса «{base}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        group = data["groups"][0]
        title = group["group"]["trail"][-1]
        wanted = grade.casefold()
        matches = [record for record in group["records"]
                   if wanted in record["record"]["trail"][-1].casefold()]
        if not matches:
            known = "; ".join(f"«{record['record']['trail'][-1]}»" for record in group["records"][:8])
            return (f"В классе «{title}» нет записи с указанием «{grade}» среди разобранных составов "
                    f"[{group['group']['evidence_id']}]. Доступные записи: {known or 'нет'}.", evidence)
        if len(matches) > 1:
            known = "; ".join(f"«{record['record']['trail'][-1]}»" for record in matches)
            return (f"Под «{grade}» в классе «{title}» подходит несколько записей: {known}. "
                    "Уточните марку или сорт.", evidence)
        record = matches[0]
        lines = [f"**{record['record']['trail'][-1]}** [{record['record']['evidence_id']}]", ""]
        for share in record["shares"]:
            lines.append(f"- {', '.join(share['components'])}: {share['relation']} "
                         f"{share['percent']} % [{share['evidence']['evidence_id']}]")
        lines += ["", source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def compare_gas_grades(self, base, first, second, mode):
        """Compare two grades of one class from a single class export, in code.

        «Что общего» shows only components present in both records; «чем
        отличаются» shows only components whose set of limits differs; a plain
        «сравни марки» shows the full side-by-side table.
        """
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        result = await run("analyze_gas_composition", {"path": resource["path"], "base": base, "limit": 30})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать состав класса «{base}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        group = data["groups"][0]
        title = group["group"]["trail"][-1]
        records = group["records"]

        def pick(grade):
            found = [record for record in records
                     if re.search(rf"(?<![\d.,]){re.escape(grade)}(?![\d])",
                                  record["record"]["trail"][-1])]
            return found

        left, right = pick(first), pick(second)
        missing = [grade for grade, found in ((first, left), (second, right)) if not found]
        if missing:
            known = "; ".join(f"«{record['record']['trail'][-1]}»" for record in records[:8])
            return (f"В классе «{title}» нет разобранных марок с обозначением "
                    f"{', '.join('«' + grade + '»' for grade in missing)} "
                    f"[{group['group']['evidence_id']}]. Доступные записи: {known or 'нет'}.", evidence)
        if len(left) > 1 or len(right) > 1:
            ambiguous = [record["record"]["trail"][-1] for record in left + right]
            return (f"Под указанные обозначения подходит несколько записей: "
                    f"{'; '.join('«' + name + '»' for name in ambiguous)}. Уточните марку.", evidence)
        left_record, right_record = left[0], right[0]

        def limits(record):
            table = {}
            for share in record["shares"]:
                name = ", ".join(share["components"])
                table[name] = share
            return table

        left_table, right_table = limits(left_record), limits(right_record)
        names = list(dict.fromkeys([*left_table, *right_table]))

        def differs(name):
            one, two = left_table.get(name), right_table.get(name)
            if one is None or two is None:
                return True
            return (one["relation"], one["percent"]) != (two["relation"], two["percent"])

        if mode == "cleanest":
            def main_share(record):
                main = [share for share in record["shares"]
                        if share["components"] == [record["base"]]]
                try:
                    return Decimal(main[0]["percent"]) if main else None
                except (InvalidOperation, KeyError):
                    return None

            left_value, right_value = main_share(left_record), main_share(right_record)
            left_title_one = left_record["record"]["trail"][-1]
            right_title_one = right_record["record"]["trail"][-1]
            if left_value is None or right_value is None:
                missing_side = left_title_one if left_value is None else right_title_one
                return (f"У записи «{missing_side}» нет числовой доли основного газа, "
                        f"поэтому сравнить чистоту нельзя. "
                        f"Доступные компоненты: {', '.join(names) or 'не указаны'}.", evidence)
            if left_value == right_value:
                verdict = (f"**По заявленной нижней границе марки равны:** "
                           f"{left_record['base']} {left_value.normalize():f} % у обеих.")
            else:
                best_record, best_value = ((left_record, left_value) if left_value > right_value
                                           else (right_record, right_value))
                verdict = (f"**Чище «{best_record['record']['trail'][-1]}»** "
                           f"[{best_record['record']['evidence_id']}] — "
                           f"{best_record['base']} ≥ {best_value.normalize():f} %.")
            lines = [verdict, "",
                     "Сравнение по заявленной нижней границе основного газа:", ""]
            for record in (left_record, right_record):
                main = [share for share in record["shares"]
                        if share["components"] == [record["base"]]]
                value = (f"{main[0]['relation']} {main[0]['percent']} % "
                         f"[{main[0]['evidence']['evidence_id']}]" if main else "доля не указана")
                lines.append(f"- **{record['record']['trail'][-1]}** "
                             f"[{record['record']['evidence_id']}] — {record['base']} {value}")
            lines += ["", "Предел «≥» — нижняя граница: фактическая доля может быть выше.",
                      source_footer(resource, data)]
            return "\n".join(lines), evidence
        if mode == "common":
            names = [name for name in names if name in left_table and name in right_table]
        elif mode == "difference":
            names = [name for name in names if differs(name)]

        left_title = left_record["record"]["trail"][-1]
        right_title = right_record["record"]["trail"][-1]
        head = {"common": "Общие компоненты", "difference": "Отличия"}.get(mode, "Сравнение")
        lines = [f"**{head}: «{left_title}» и «{right_title}»**",
                 f"[{left_record['record']['evidence_id']}] · "
                 f"[{right_record['record']['evidence_id']}]", ""]
        if mode == "common" and not names:
            lines += ["В разобранных составах общих компонентов нет."]
        elif mode == "difference" and not names:
            lines += ["По разобранным составам записи совпадают: отличий в наборе и пределах "
                      "компонентов нет."]
        elif mode == "common":
            lines += ["Компонент указан в обеих марках; пределы могут различаться.", ""]
        elif mode == "difference":
            lines += ["Показаны только компоненты, которых нет в одной из марок или чей "
                      "предел отличается.", ""]

        def cell(share):
            if share is None:
                return "не указан"
            return (f"{share['relation']} {share['percent']} % "
                    f"[{share['evidence']['evidence_id']}]")

        if names:
            lines += ["| Компонент | " + left_title + " | " + right_title + " |",
                      "|---|---|---|"]
            for name in names:
                lines.append(f"| {name} | {cell(left_table.get(name))} "
                             f"| {cell(right_table.get(name))} |")
        lines += ["", "Сравниваются только разобранные записи класса. «Не указан» означает, "
                      "что примесь не указана в прочитанном составе, а не что её физически нет.",
                  source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def list_gas_grades(self, base):
        """List every grade of one gas class from a single analyze_gas_composition call."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        result = await run("analyze_gas_composition", {"path": resource["path"], "base": base, "limit": 30})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать состав класса «{base}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        group = data["groups"][0]
        title = group["group"]["trail"][-1]
        records = group["records"]
        if not records:
            return (f"В классе «{title}» не найдено записей с числовыми долями основного газа "
                    f"[{group['group']['evidence_id']}]. Записей без разобранного состава: "
                    f"{group['unranked_records']}.", evidence)
        lines = [f"**{title} — марки ({len(records)})**", ""]
        lines.extend(f"- **{record['record']['trail'][-1]}** [{record['record']['evidence_id']}]"
                     for record in records)
        if group["unranked_records"]:
            lines += ["", f"Записей без разобранного состава: {group['unranked_records']} — "
                          "их доли не перечислены."]
        lines += ["", source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def rank_gas_grades(self, base, descending=True):
        """List gas grades ordered by the declared share of the main gas, in code."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        result = await run("analyze_gas_composition", {"path": resource["path"], "base": base, "limit": 30})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать состав класса «{base}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        group = data["groups"][0]
        title = group["group"]["trail"][-1]
        records = list(group["records"])
        if not records:
            return (f"В классе «{title}» не найдено записей с числовыми долями основного газа "
                    f"[{group['group']['evidence_id']}]. Сортировать нечего.", evidence)
        def main_value(row):
            shares = [share for share in row["shares"] if share["components"] == [row["base"]]]
            try:
                return Decimal(shares[0]["percent"]) if shares else Decimal(-1)
            except (InvalidOperation, KeyError):
                return Decimal(-1)

        records.sort(key=main_value, reverse=descending)
        order = "по убыванию" if descending else "по возрастанию"
        lines = [f"**{title} — марки {order} доли основного газа**", ""]
        for index, record in enumerate(records, start=1):
            main = [share for share in record["shares"] if share["components"] == [record["base"]]]
            value = (f"{main[0]['relation']} {main[0]['percent']} % "
                     f"[{main[0]['evidence']['evidence_id']}]" if main else "доля не указана")
            lines.append(f"{index}. **{record['record']['trail'][-1]}** "
                         f"[{record['record']['evidence_id']}] — {value}")
        lines += ["", source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def compare_gas_classes(self, base, other):
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        result = await run("analyze_gas_composition", {"path": resource["path"], "base": base, "compare_with": other})
        if not result["ok"]:
            error = result["error"]
            return f"Сравнение по IACPaaS не удалось. {error['message']} {error['hint']}", {}

        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        groups = [row["group"] for row in data["groups"]]
        common = data["common_impurities"]
        labels = ", ".join(row["component"] for row in common)
        summary = f"**Общие примеси ({len(common)})** — {labels}." if common else "Общих примесей в прочитанных записях не найдено."
        lines = [summary, "", "Сравнены классы " + " и ".join(
            f"«{group['trail'][-1]}» [{group['evidence_id']}]" for group in groups) + "."]
        if common:
            lines += ["", "Каждый компонент указан с верхним пределом хотя бы в одной марке каждого класса.", ""]
            for row in common:
                sources = [f"«{ref['trail'][len(group['trail'])]}» [{ref['evidence_id']}]"
                           for group, ref in zip(groups, (row["left"], row["right"]))]
                lines.append(f"- **{row['component']}** — " + " · ".join(sources))
        lines += ["", source_footer(resource, data) + ""]
        return "\n".join(lines), evidence

    async def describe_gas_pair(self, first, second):
        """Describe two gas classes side by side, one composition read each."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        evidence, blocks, titles = {}, [], []
        for base in (first, second):
            result = await run("analyze_gas_composition", {"path": resource["path"], "base": base, "limit": 30})
            if not result["ok"]:
                error = result["error"]
                blocks.append(f"**{base}** — не удалось прочитать: {error['message']}")
                continue
            data = result["data"]
            evidence.update({item["evidence_id"]: item for item in collect_evidence(data)})
            group = data["groups"][0]
            title = group["group"]["trail"][-1]
            titles.append(title)
            if not group["records"]:
                blocks.append(f"**{title}** — записей с числовыми долями не найдено "
                              f"[{group['group']['evidence_id']}]; утверждать отсутствие примесей нельзя.")
                continue
            lines = [f"**{title}**"]
            for record in group["records"]:
                impurities = [share for share in record["shares"]
                              if share["components"] != [record["base"]]]
                if not impurities:
                    lines.append(f"- {record['record']['trail'][-1]} "
                                 f"[{record['record']['evidence_id']}] — пределы примесей не указаны")
                    continue
                listed = "; ".join(
                    f"{', '.join(share['components'])} {share['relation']} {share['percent']} % "
                    f"[{share['evidence']['evidence_id']}]" for share in impurities)
                lines.append(f"- {record['record']['trail'][-1]} "
                             f"[{record['record']['evidence_id']}] — {listed}")
            blocks.append("\n".join(lines))
        headers = " и ".join(f"«{title}»" for title in titles) or f"«{first}» и «{second}»"
        text = "\n\n".join([f"**Примеси: {headers}**", *blocks,
                            source_footer(resource, data, 10)])
        return text, evidence

    async def count_structure(self, metric, candidates):
        """Count nodes or edges of one catalog resource at the deepest fixed depth."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        resource = None
        for query in candidates:
            listing = await run("list_inforesources", {"query": query})
            if not listing["ok"]:
                continue
            rows = listing["data"]["resources"]
            if not rows:
                continue
            resource = pick_catalog_resource(rows, self.user_request)
            break
        if resource is None:
            return ("Не удалось однозначно найти ресурс по названию из вопроса. "
                    "Уточните точный путь так, как он указан в list_inforesources."), {}
        result = await run("count_graph", {"path": resource["path"], "depth": 3})
        for depth in (2, 1):
            if result["ok"] or result["error"]["code"] != "RESULT_LIMIT":
                break
            result = await run("count_graph", {"path": resource["path"], "depth": depth})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось посчитать структуру «{resource['title']}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        counts = data["counts"]
        self.structure_depth = max(self.structure_depth or 0, data["requested_depth"])
        value = counts["edge_occurrences"] if metric == "edges" else counts["node_occurrences"]
        label = {"edges": "связей", "nodes": "вершин", "records": "узлов графа (записей)"}[metric]
        lines = [f"**{resource['title']} — {label}: {value}**", "",
                 *((["Отдельного счётчика «записей» API не возвращает: ниже — число узлов "
                     "полученного фрагмента."] if metric == "records" else [])), "",
                 f"Прочитан фрагмент глубины {data['requested_depth']}, "
                 f"включая предков. Это размер полученного фрагмента, а не полного графа.",
                 "", f"[{next(iter(evidence))}] — статистика этого фрагмента.",
                 f"Источник — «{resource['title']}», живой API IACPaaS, "
                 f"шаг {data['export_sha256'][:12]}…."]
        return "\n".join(lines), evidence

    async def read_depth_fragment(self, candidates, depth):
        """Read one resource at exactly the requested depth and report both counts."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        resource = None
        for query in candidates:
            listing = await run("list_inforesources", {"query": query})
            if not listing["ok"] or not listing["data"]["resources"]:
                continue
            resource = pick_catalog_resource(listing["data"]["resources"], self.user_request)
            break
        if resource is None:
            return ("Не удалось однозначно найти ресурс по названию из вопроса. "
                    "Уточните точный путь так, как он указан в list_inforesources."), {}
        result = await run("get_subgraph", {"path": resource["path"], "depth": depth})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать фрагмент «{resource['title']}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        counts = data["counts"]
        self.structure_depth = max(self.structure_depth or 0, data["requested_depth"])
        scope = ("Корень без потомков: это ещё не весь ресурс." if depth == 0
                 else "Это размер полученного фрагмента, а не полного графа.")
        lines = [f"**{resource['title']} — фрагмент глубины {depth}**", "",
                 f"В полученном фрагменте — **{counts['node_occurrences']}** вершин "
                 f"и **{counts['edge_occurrences']}** связей.", "", scope,
                 "", f"[{next(iter(evidence))}] — статистика этого фрагмента.",
                 source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def filter_gas_grades(self, base, component):
        """List grades of one class whose composition includes the given component."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        result = await run("analyze_gas_composition", {"path": resource["path"], "base": base, "limit": 30})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать состав класса «{base}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        group = data["groups"][0]
        title = group["group"]["trail"][-1]
        wanted = component.casefold()
        hits = []
        for record in group["records"]:
            for share in record["shares"]:
                if share["components"] == [record["base"]]:
                    continue
                # A grouped component like ["N", "Ar"] still matches N or Ar.
                if any(name.casefold() == wanted for name in share["components"]):
                    hits.append((record, share))
                    break
        shown = component_display(component)
        if not hits:
            return (f"В классе «{title}» среди разобранных составов компонент «{shown}» "
                    f"не указан [{group['group']['evidence_id']}]. Это относится только к "
                    f"прочитанным записям; записей без состава: {group['unranked_records']}.",
                    evidence)
        lines = [f"**{title} — марки с примесью «{shown}»**", ""]
        for record, share in hits:
            lines.append(f"- **{record['record']['trail'][-1]}** "
                         f"[{record['record']['evidence_id']}] — {', '.join(share['components'])} "
                         f"{share['relation']} {share['percent']} % "
                         f"[{share['evidence']['evidence_id']}]")
        lines += ["", source_footer(resource, data)]
        return "\n".join(lines), evidence

    async def select_gas_by_threshold(self, base, relation, value):
        """List grades whose main-gas share satisfies the requested threshold."""
        async def run(name, arguments):
            result = await self.execute(Call(name, name, arguments))
            if result.get("ok"):
                self.calls_in_turn += 1
            self.trace.add("tool_call", name=name, arguments=arguments, result=result)
            return result

        listing = await run("list_inforesources", {"query": GAS_DATABASE})
        if not listing["ok"]:
            return listing["error"]["message"], {}
        resource = next((row for row in listing["data"]["resources"] if row["title"] == GAS_DATABASE), None)
        if resource is None:
            return f"В каталоге MCP не найдена «{GAS_DATABASE}».", {}
        result = await run("analyze_gas_composition", {"path": resource["path"], "base": base, "limit": 30})
        if not result["ok"]:
            error = result["error"]
            return (f"Не удалось прочитать состав класса «{base}»: {error['message']} "
                    f"{(error.get('hint') or '')}".strip(), {})
        data = result["data"]
        evidence = {item["evidence_id"]: item for item in collect_evidence(data)}
        group = data["groups"][0]
        title = group["group"]["trail"][-1]
        hits = []
        for record in group["records"]:
            main = [share for share in record["shares"] if share["components"] == [record["base"]]]
            if not main or main[0]["relation"] not in {"≥", "="}:
                continue
            try:
                share_value = Decimal(main[0]["percent"])
            except (InvalidOperation, KeyError):
                continue
            if (share_value >= value) if relation == "≥" else (share_value <= value):
                hits.append((record, main[0]))
        phrase = f"{relation} {value.normalize():f} %"
        if not hits:
            return (f"В классе «{title}» нет разобранных марок с долей основного газа {phrase} "
                    f"[{group['group']['evidence_id']}]. Записей без состава: "
                    f"{group['unranked_records']}.", evidence)
        hits.sort(key=lambda pair: Decimal(pair[1]["percent"]), reverse=True)
        lines = [f"**{title} — марки с долей основного газа {phrase}**", ""]
        for record, share in hits:
            lines.append(f"- **{record['record']['trail'][-1]}** "
                         f"[{record['record']['evidence_id']}] — {record['base']} "
                         f"{share['relation']} {share['percent']} % "
                         f"[{share['evidence']['evidence_id']}]")
        lines += ["", "Сравниваются только нижние границы (≥ или =), верхние пределы сюда не входят.",
                  source_footer(resource, data)]
        return "\n".join(lines), evidence

    def ungrounded_fallback(self, ledger, reason):
        """Say that the model's text was not tied to the data, and show the scope.

        A read happened, so silence would waste it; but an uncited answer would be
        exactly the general-knowledge guess this agent must not present. The
        fallback cites what was read and states the limit without inventing facts.
        """
        lines = [f"Прямого подтверждения в прочитанных записях нет, поэтому " + reason, ""]
        shown = 0
        for ref, item in ledger.items():
            if item.get("source") not in ("live_api", "saved_snapshot"):
                continue
            trail = " → ".join(item.get("trail") or []) or item.get("pointer") or "(корень)"
            lines.append(f"- {trail} [{ref}]")
            shown += 1
            if shown >= 6:
                break
        if not shown:
            lines.append("Чтения с подтверждаемым отпечатком экспорта в этом ходе не было.")
        lines += ["", "Уточните свойство или раздел, чтобы агент мог прочитать нужную запись IACPaaS."]
        self.trace.add("answer_guard", reason="ungrounded_after_read")
        return "\n".join(lines)

    async def finish_reads(self, searches, evidence=None):
        self.request_completion(
            "Заверши ответ на исходный вопрос по уже полученным данным IACPaaS. "
            "Используй ссылки [E...] на записи или результаты поиска. "
            "Ограничь вывод проверенными фрагментами. Если искомые данные не получены, "
            "укажи, что найдено и чего не хватает для ответа."
        )
        try:
            turn = await self.model_step([], final=True)
        except AgentError:
            turn = None
        if turn is not None:
            if not turn.calls and turn.text.strip():
                feedback = self.citation_feedback(turn.text, evidence)
                if feedback:
                    self.request_completion(feedback + " Новые инструменты недоступны; "
                                            "оставь только подтверждённые выводы и укажи недостающие данные.")
                    try:
                        corrected = await self.model_step([], final=True, citation_repair=True)
                    except AgentError:
                        corrected = None
                    if corrected is not None and not corrected.calls and corrected.text.strip():
                        return self.finish(corrected.text, evidence)
                    if corrected is not None:
                        for call in corrected.calls:
                            self.model.add_result(call, failure("READ_FINISHED", "Поиск завершён.",
                                                                "Инструменты больше недоступны."))
                return self.finish(turn.text, evidence)
            for call in turn.calls:
                self.model.add_result(call, failure("READ_FINISHED", "Поиск завершён.", "Подведи итог по результатам."))
        lines = ["Поиск в IACPaaS завершён. Подтвердить запрошенный вывод по полученным данным не удалось."]
        if searches:
            lines.append("")
            for item in list(searches.values())[:8]:
                data = item["fields"]
                lines.append(f"- {item['resource']['title']}, запрос «{data['query']}», "
                             f"глубина {item['requested_depth']}. Совпадений: {data['total_matches']} "
                             f"[{item['evidence_id']}].")
        return self.finish("\n".join(lines), evidence)

    async def verify_data(self, answer_index=None):
        """Re-read the exports behind one answer and compare their digests.

        Citations prove that a record existed when it was read. This check
        proves that the same export still has the same content: it is a fresh
        read, not a judgement about the wording of the answer. answer_index
        selects the answer; without it the latest answered turn is used.
        """
        if answer_index is not None:
            local_index = answer_index - self.answer_index_offset - 1
            if not 0 <= local_index < len(self.answer_reads):
                return {"status": "unavailable",
                        "note": "Данные для проверки этого ответа не хранятся в памяти диалога."}
            source = self.answer_reads[local_index]["reads"]
        else:
            source = self.answer_reads[-1]["reads"] if self.answer_reads else []
        reads = []
        seen = set()
        for item in source:
            key = (item["name"], json.dumps(item["arguments"], sort_keys=True, ensure_ascii=False))
            if key in seen:
                continue
            seen.add(key)
            reads.append(item)
        if not reads:
            return {"status": "unavailable",
                    "note": "Для этого ответа проверять нечего: в нём нет источников для повторного чтения через MCP."}
        results, evidence = [], {}
        for index, item in enumerate(reads, start=1):
            call = Call(f"verify-{index}", item["name"], dict(item["arguments"]))
            try:
                result = await self.execute(call)
            except Exception:
                results.append({"tool": item["name"], "path": item["path"],
                                "status": "error", "detail": "Сбой соединения с MCP."})
                continue
            if not result.get("ok"):
                error = result.get("error") or {}
                changed = item["name"] == "read_export_node" and error.get("code") == "EXPORT_CHANGED"
                results.append({"tool": item["name"], "path": item["path"],
                                "status": "changed" if changed else "error",
                                "detail": " ".join(filter(None, (error.get("message"), error.get("hint"))))})
                continue
            data = result.get("data") or {}
            evidence.update({ref["evidence_id"]: ref for ref in collect_evidence(data)})
            if item["kind"] == "listing":
                fresh = json.dumps(data.get("resources"), ensure_ascii=False, sort_keys=True)
                same = fresh == item["snapshot"]
                results.append({"tool": item["name"], "path": item["path"],
                                "query": item.get("query"),
                                "status": "verified" if same else "changed",
                                "before": f"{len(json.loads(item['snapshot'] or '[]'))} строк",
                                "after": f"{len(data.get('resources') or [])} строк"})
                continue
            digest = data.get("export_sha256")
            same = digest == item["export_sha256"]
            results.append({"tool": item["name"], "path": item["path"],
                            "depth": data.get("requested_depth", item["depth"]),
                            "status": "verified" if same else "changed",
                            "before": item["export_sha256"][:12],
                            "after": (digest or "")[:12]})
        status = ("changed" if any(row["status"] == "changed" for row in results)
                  else "error" if any(row["status"] == "error" for row in results)
                  else "verified")
        notes = {
            "verified": "Экспорт перечитан: отпечаток совпал, данные не менялись с момента ответа.",
            "changed": "Экспорт изменился после ответа: прежние выводы относились к старой версии данных.",
            "error": "Не все источники удалось перечитать. Проверка данных не завершена.",
        }
        self.evidence.update(evidence)
        self.trace.add("data_verification", status=status, results=results)
        return {"status": status, "note": notes[status], "results": results}

    def context_stats(self):
        """Describe the model context: messages, characters and a rough size.

        The UI shows this so a user can see the history growing before it starts
        to crowd out the question.
        """
        history = getattr(self.model, "history", []) or []
        text = json.dumps(history, ensure_ascii=False, default=str)
        turns = sum(1 for item in history
                    if isinstance(item, dict) and item.get("role") == "user")
        return {"messages": len(history), "turns": turns, "characters": len(text),
                "compacted": bool(getattr(self, "compactions", []))}

    def _turn_ranges(self, history):
        """Split history into (system prefix, whole turns) by user messages."""
        starts = [index for index, item in enumerate(history)
                  if isinstance(item, dict) and item.get("role") == "user"]
        if not starts:
            return len(history), []
        ranges = []
        for position, start in enumerate(starts):
            end = starts[position + 1] if position + 1 < len(starts) else len(history)
            ranges.append((start, end))
        return starts[0], ranges

    @staticmethod
    def _turn_summary(history, start, end):
        question = assistant = ""
        for item in history[start:end]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role == "user" and not question and isinstance(content, str):
                question = " ".join(content.split())
            elif role == "assistant" and isinstance(content, str) and content.strip():
                assistant = " ".join(content.split())
        question = question[:220]
        assistant = assistant[:260]
        if question and assistant:
            return f"- Вопрос: {question} Ответ: {assistant}"
        return f"- Вопрос: {question}" if question else ""

    def compact_history(self, keep_turns=2):
        """Replace older turns with one short in-code summary.

        Whole turns are removed, never single tool messages, so a tool call can
        never lose its result. The summary is built from the dialogue itself: it
        is a memory aid, not a new source of facts.
        """
        history = getattr(self.model, "history", None)
        if not isinstance(history, list):
            return {"compacted": False, "reason": "У модели нет истории в памяти."}
        prefix, ranges = self._turn_ranges(history)
        if len(ranges) <= keep_turns + 1:
            # context_stats() also reports whether an earlier call compacted the
            # history, so the explicit result must come after it.
            return {**self.context_stats(), "compacted": False,
                    "reason": "Сжимать пока нечего: диалог короткий."}
        dropped, kept = ranges[:-keep_turns], ranges[-keep_turns:]
        lines = [self._turn_summary(history, start, end) for start, end in dropped]
        lines = [line for line in lines if line]
        summary = ("Краткая сводка предыдущих ходов этого диалога. "
                   "Это память о разговоре, а не подтверждённые данные: "
                   "для фактов нужен новый вызов инструмента.\n\n" + "\n".join(lines[-12:]))
        replacement = [{"role": "user", "content": summary},
                       {"role": "assistant", "content": "Принято. Продолжаю с учётом сводки."}]
        head = history[:prefix]
        tail = history[kept[0][0]:]
        history[:] = head + replacement + tail
        # A stored retry context points at the old history length; after a
        # compaction that offset would delete the wrong slice, so it is dropped.
        self.retry_context = None
        # Keep indices already sent to the browser stable when pruning old reads.
        dropped_answers = max(0, len(self.answer_reads) - len(kept))
        del self.answer_reads[:dropped_answers]
        self.answer_index_offset += dropped_answers
        self.compactions.append({"dropped_turns": len(dropped), **self.context_stats()})
        self.trace.add("context_compacted", dropped_turns=len(dropped),
                       messages=len(history), characters=len(json.dumps(history, ensure_ascii=False, default=str)))
        return {"compacted": True, "dropped_turns": len(dropped), **self.context_stats()}

    async def answer(self, question):
        if len(question) > 8000:
            raise AgentError("Вопрос длиннее 8000 символов. Сократите запрос.")
        self.write_in_turn = False
        if self.replay is None:
            return await self.answer_turn(question)

        previous = self.retry_context
        self.retry_context = None
        repeated = False
        if (previous is not None and previous.question == question
                and previous.calls > 0 and should_replay_repeat(question)):
            # Treat an immediate re-ask of a question that actually read data as a
            # retry of the same turn. A turn without successful reads is never
            # rolled back: it may be an operation over the previous answer, so the
            # repeat must see that answer instead of replaying the old text.
            del self.model.history[previous.history_length:]
            self.known_paths = previous.paths.copy()
            self.known_resources = previous.resources.copy()
            self.evidence = previous.evidence.copy()
            repeated = True
        self.trace.add("repeat_decision", question=question, replay=repeated,
                       previous_calls=previous.calls if previous else 0)
        context = RetryContext(question, len(self.model.history), self.known_paths.copy(),
                               self.evidence.copy(), self.known_resources.copy(), repeated)
        answer = await self.answer_turn(question)
        if not self.write_in_turn:
            context.calls = self.calls_in_turn
            self.retry_context = context
        return answer

    async def answer_turn(self, question):
        self.user_request = question
        self.calls_in_turn = 0
        self.structure_depth = None
        self.turn_reads = []
        self.trace.add("user", text=question)
        self.model.add_user(question)
        grades = explicit_wire_grades(question)
        arithmetic = parse_arithmetic(question)
        if (self.wire_selection or grades) and (arithmetic or needs_wire_scale(question)):
            if len(grades) > 1 or EARLIER_ANSWER.search(question):
                return self.finish("Уточните одну марку проволоки и элемент для расчёта.", {})
            if arithmetic is None:
                arithmetic = await self.interpret_wire_calculation(question)
            if arithmetic is None:
                return self.finish("Уточните операцию, элемент и число, например «Умножь содержание хрома на 2».", {})
            if grades:
                arithmetic = WireCalculation(arithmetic.operation, arithmetic.factor, arithmetic.symbol, grades[0])
            return await self.transform_wire_measurement(arithmetic)
        # A bare follow-up («Какие?») refers to the topic of the previous turn. A
        # full question starts a new topic, so a stale subject is never inherited.
        topic, self.follow_up = self.follow_up, None
        wire_selection = parse_wire_component_selection(question)
        if wire_selection and {"list_inforesources", "search_inforesource", "read_export_node"} <= self.tools.keys():
            answer, evidence = await self.select_wire_component(*wire_selection)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        wire = parse_wire_request(question)
        if wire:
            grade, symbol, contextual = wire
            wire_topic = self.wire_selection or (topic[1] if topic and topic[0] == "wire_grade" else None)
            if (grade or wire_topic) and {"list_inforesources", "search_inforesource", "read_export_node"} <= self.tools.keys():
                path = None
                if grade is None:
                    path, grade = wire_topic
                elif self.wire_selection and normalize(grade) != normalize(self.wire_selection[1]):
                    self.wire_selection = None
                self.wire_measurement = None
                answer, evidence, _ = await self.read_wire_component(grade, symbol, path)
                self.evidence.update(evidence)
                return self.finish(answer, evidence, absence_checked=True)
            if contextual and topic is None and not self.answer_reads:
                return self.finish("Укажите точную марку или сначала найдите её в базе.", {})
        if "list_fund_resources" in self.tools and FUND_LIST_QUERY.fullmatch(question.strip()):
            answer = await self.list_current_fund()
            self.finish(answer, {})
            self.last_grounding = None
            return answer
        if follow_up_question(question) and topic:
            kind, subject = topic
            if (kind == "grades"
                    and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys()):
                answer, evidence = await self.count_gas_grades_for(subject, list_grades=True)
                self.evidence.update(evidence)
                self.follow_up = ("grades", subject)
                return self.finish(answer, evidence, absence_checked=True)
        percent_rank = percent_ranking_question(question)
        if percent_rank and {"list_inforesources", "get_subgraph"} <= self.tools.keys():
            answer, evidence = await self.explain_percent_ranking(percent_rank)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        root_children = root_children_question(question)
        if root_children and {"list_inforesources", "get_subgraph"} <= self.tools.keys():
            answer, evidence = await self.list_root_children(*root_children)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        lookup = resource_lookup_question(question)
        if lookup and "list_inforesources" in self.tools:
            answer, evidence = await self.lookup_resource(lookup)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        folder = folder_list_question(question)
        if folder is not None:
            answer, evidence = await self.explain_fund_folder(folder)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        limit_list = limit_list_question(question)
        if limit_list and {"list_inforesources", "get_subgraph"} <= self.tools.keys():
            answer, evidence = await self.list_first_records(*limit_list)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        inside = inside_resource_question(question)
        if inside and {"list_inforesources", "search_inforesource"} <= self.tools.keys():
            answer, evidence = await self.search_inside_resource(*inside)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        if catalog_list_question(question) and "list_inforesources" in self.tools:
            answer, evidence = await self.list_catalog()
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        if catalog_count_question(question) and "list_inforesources" in self.tools:
            answer, evidence = await self.count_catalog()
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        if catalog_largest_question(question) and "list_inforesources" in self.tools:
            answer, evidence = await self.refuse_catalog_size()
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        comparison = GAS_COMPARISON_QUERY.fullmatch(question.strip())
        pair = gas_comparison_question(question) if comparison is None else None
        if pair or comparison:
            if {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
                base, other = pair if pair else (comparison["base"], comparison["other"])
                answer, evidence = await self.compare_gas_classes(base, other)
                self.evidence.update(evidence)
                return self.finish(answer, evidence)
        grade_pair = gas_grade_pair_question(question)
        if grade_pair and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.compare_gas_grades(*grade_pair)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        if gas_class_list_question(question) and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.list_gas_classes()
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        if gas_database_totals_question(question) and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.count_all_gas_grades()
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        cleaner = gas_cleaner_than_question(question)
        if cleaner and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.find_gas_cleaner_than(cleaner)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        dirtiest = gas_dirtiest_question(question)
        if dirtiest is not None and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.find_cleanest_gas(dirtiest, ascending=True)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        cleanest = gas_cleanest_question(question)
        if cleanest is not None and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.find_cleanest_gas(cleanest)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        impurities = gases_with_impurities_question(question)
        if impurities and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            symbols, exclude = impurities
            answer, evidence = await self.find_gases_with_impurities(symbols, exclude)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        both = gas_pair_question(question)
        if both and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.describe_gas_pair(*both)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=True)
        base = gas_class_question(question)
        if base and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.describe_gas_class(base)
            self.evidence.update(evidence)
            # The fast path already states the exact limit it hit; do not replace
            # its honest message with the generic guard text.
            return self.finish(answer, evidence, absence_checked=True)
        grade = gas_grade_question(question)
        if grade and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.describe_gas_grade(*grade)
            self.evidence.update(evidence)
            return self.finish(answer, evidence)
        multi_grades = gas_grades_count_question(question)
        if multi_grades and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.count_gas_grades_for(multi_grades)
            self.evidence.update(evidence)
            self.follow_up = ("grades", multi_grades)
            return self.finish(answer, evidence, absence_checked=True)
        grades = gas_grades_list_question(question)
        if grades and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.list_gas_grades(grades)
            self.evidence.update(evidence)
            return self.finish(answer, evidence)
        ranking = gas_ranking_question(question)
        if ranking and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.rank_gas_grades(*ranking)
            self.evidence.update(evidence)
            return self.finish(answer, evidence)
        fragment = explicit_depth_question(question)
        if fragment and {"list_inforesources", "get_subgraph"} <= self.tools.keys():
            answer, evidence = await self.read_depth_fragment(*fragment)
            self.evidence.update(evidence)
            return self.finish(answer, evidence, absence_checked=fragment[1] > 0)
        structure = structure_count_question(question)
        if structure and {"list_inforesources", "count_graph"} <= self.tools.keys():
            answer, evidence = await self.count_structure(*structure)
            self.evidence.update(evidence)
            return self.finish(answer, evidence)
        threshold = gas_threshold_question(question)
        if threshold and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.select_gas_by_threshold(*threshold)
            self.evidence.update(evidence)
            return self.finish(answer, evidence)
        component = gas_component_filter(question)
        if component and {"list_inforesources", "analyze_gas_composition"} <= self.tools.keys():
            answer, evidence = await self.filter_gas_grades(*component)
            self.evidence.update(evidence)
            return self.finish(answer, evidence)
        transform = bool(ANSWER_TRANSFORM.search(question.strip()))
        if transform and not EARLIER_ANSWER.search(question) and not re.search(r"(?i)\bв\s+баз[еи]\b", question):
            return await self.transform_answer(question)
        changing = CHANGE_SELECTION.search(question)
        excluded_record = None
        if self.wire_selection and (changing or WIRE_CONTEXT.search(question) or CONTINUATION.search(question)):
            _, active_grade = self.wire_selection
            context = (f"Выбрана марка {active_grade}. " +
                       ("Выбери другую марку и приведи ссылку на её запись."
                        if changing else "Отнеси уточнение к этой марке, если пользователь не указал другую."))
            self.model.history[-1]["content"] = f"{question}\n\nКонтекст диалога: {context}"
            if changing:
                excluded_record = self.wire_selection
                self.wire_selection = self.wire_measurement = None
        calls = 0
        successful_read = False
        composition_read = False
        searches = {}
        needs_live_data = needs_composition_answer(question)
        needs_impurity = needs_impurity_answer(question)
        # Any read that produced citations counts as grounding; a catalog listing
        # alone is a read, and is handled by the ungrounded guard above.
        loads_data = False
        turn_evidence = ({ref: row for ref, row in self.evidence.items() if wire_record(row) != excluded_record}
                         if excluded_record else {} if needs_live_data else None)
        no_live_data = ("Для этого вопроса не получены записи составов из IACPaaS. "
                        "Проверьте журнал вызовов и доступ к ресурсу с составами.")
        retried_without_data = False
        retried_composition = False
        retried_citations = False
        retried_ungrounded = False
        for round_index in range(self.max_rounds):
            # The model must discover exact paths before being offered graph reads.
            visible = [self.tools[name] for name in sorted(self.tools)
                       if self.known_paths or name in DISCOVERY_TOOLS | WRITE_TOOLS]
            turn = await self.model_step(visible, allow_replay=not (transform or changing or WIRE_CONTEXT.search(question)
                                                                  or CONTINUATION.search(question)),
                                         round=round_index + 1)
            if not turn.calls:
                if not turn.text.strip():
                    raise AgentError("Модель не вернула ни ответ, ни вызов инструмента.")
                # A question about gases that needs a property answer is still a
                # data question. Answering it from general knowledge on round one,
                # without a single read, is the indirection failure the funds are
                # meant to prevent.
                if not successful_read and not loads_data and (
                        needs_data_properties(question) or needs_data_content(question)):
                    if not retried_without_data and round_index + 1 < self.max_rounds:
                        retried_without_data = True
                        self.request_completion(
                            "Ответ дан без единого чтения IACPaaS, хотя вопрос требует данных. "
                            "Прочитай подходящий ресурс и ответь по нему со ссылками. "
                            "Если нужного свойства или записей в ресурсе нет, прямо скажи об этом "
                            "и назови, что именно прочитано. Не отвечай из общих знаний и не "
                            "описывай ресурс по его названию.")
                        continue
                    if not retried_ungrounded:
                        retried_ungrounded = True
                        self.request_completion(
                            "Ответ не опирается на прочитанные данные IACPaaS. "
                            "Либо прочитай ресурс и ответь по нему со ссылками, либо честно скажи, "
                            "что в доступных ресурсах этого свойства нет, и укажи границы.")
                        continue
                    return self.finish(
                        "Ответить по данным IACPaaS не удалось: модель не прочитала ни одной записи.\n\n"
                        "Вопрос требует данных из ресурса, поэтому описывать его по названию или "
                        "отвечать по общим сведениям агент не будет. Прочитайте ресурс отдельным "
                        "запросом, например «Покажи все базы», «Какие классы под корнем Базы "
                        "технологических газов» или «Какие марки есть у гелия».",
                        turn_evidence)
                if needs_live_data and not successful_read:
                    if not retried_without_data and round_index + 1 < self.max_rounds:
                        retried_without_data = True
                        self.request_completion(
                            "Для ответа нужны свежие данные IACPaaS по исходному вопросу. "
                            "Для составов моногазов используй analyze_gas_composition после нахождения базы. "
                            "В остальных случаях ищи конкретные компоненты и ограничения из вопроса. "
                            "Не заменяй задачу общим поиском слова «примесь» или отчётом по всем ресурсам.")
                        continue
                    if not successful_read:
                        return self.finish(no_live_data, turn_evidence)
                if needs_impurity and not composition_read and ABSENCE_CLAIM.search(turn.text):
                    # The record node has no numeric shares; only the composition
                    # branch proves what the grade does or does not contain. A
                    # positive answer with citations is left to the audit.
                    if not retried_composition and round_index + 1 < self.max_rounds:
                        retried_composition = True
                        self.request_completion(
                            "Чтобы назвать примеси, нужны числовые доли компонентов, а не карточка записи. "
                            "Вызови analyze_gas_composition для «Базы технологических газов» с параметром base "
                            "(например, Ar) и перечисли компоненты с их пределами. "
                            "Если числовых долей нет, прямо скажи, что состав не прочитан, "
                            "и не утверждай, что примесей нет.")
                        continue
                if not retried_citations and round_index + 1 < self.max_rounds:
                    feedback = self.citation_feedback(turn.text, turn_evidence)
                    if feedback:
                        retried_citations = True
                        self.request_completion(feedback)
                        continue
                if excluded_record:
                    audit = audit_answer(turn.text, turn_evidence)
                    if audit["invalid_citations"] or not any(wire_record(row) for row in audit["sources"]):
                        return self.finish("Уточните, какую другую марку выбрать, или задайте критерий поиска.", {})
                if successful_read:
                    # The turn did read data, so the answer must either cite it or
                    # state which data is missing. An uncited answer here is a
                    # general-knowledge guess, however fluent it looks.
                    ledger = turn_evidence if turn_evidence is not None else self.evidence
                    audit = audit_answer(turn.text, ledger, self.evidence)
                    if audit["status"] == "uncited":
                        if not retried_ungrounded and round_index + 1 < self.max_rounds:
                            retried_ungrounded = True
                            self.request_completion(
                                "Ответ не опирается ни на одну прочитанную запись: в нём нет ссылок [E...]. "
                                "Либо переформулируй ответ строго по прочитанным данным и поставь ссылки "
                                "на конкретные записи, либо прямо скажи, каких сведений в этих записях нет. "
                                "Не отвечай из общих знаний о свойствах газов. Если свойство (плотность, "
                                "цена, применение) в схеме ресурса отсутствует, так и напиши и укажи, "
                                "что именно было прочитано.")
                            continue
                        return self.finish(self.ungrounded_fallback(ledger, "ответ модели не удалось "
                                                                    "связать с прочитанными записями"),
                                           turn_evidence)
                return self.finish(turn.text, turn_evidence)
            if calls + len(turn.calls) > self.max_calls:
                if not successful_read:
                    if needs_live_data:
                        for call in turn.calls:
                            self.model.add_result(call, failure("READ_FINISHED", "Лимит вызовов достигнут.", "Заверши поиск."))
                        return self.finish(no_live_data, turn_evidence)
                    raise AgentError("Достигнут лимит вызовов инструментов. Уточните или сузьте запрос.")
                for call in turn.calls:
                    self.model.add_result(call, failure("READ_FINISHED", "Лимит вызовов достигнут.", "Подведи итог по результатам."))
                break
            for call in turn.calls:
                result = await self.execute(call)
                calls += 1
                if result.get("ok"):
                    self.calls_in_turn += 1
                    if call.name in {"get_subgraph", "count_graph", "read_export_node"}:
                        depth = (result.get("data") or {}).get("requested_depth")
                        if isinstance(depth, int):
                            self.structure_depth = max(depth, self.structure_depth or 0)
                self.trace.add("tool_call", name=call.name, arguments=call.arguments, result=result)
                refs = collect_evidence(result.get("data")) if result.get("ok") else []
                self.evidence.update({r["evidence_id"]: r for r in refs})
                if turn_evidence is not None:
                    fresh = {r["evidence_id"]: r for r in refs if r["source"] == "live_api"}
                    turn_evidence.update(revalidate_evidence(self.evidence, fresh))
                    if excluded_record:
                        turn_evidence = {ref: row for ref, row in turn_evidence.items()
                                         if wire_record(row) != excluded_record}
                if refs and call.name in READ_TOOLS | SEARCH_TOOLS and (
                    not needs_live_data or any(ref["source"] == "live_api" for ref in refs)
                ):
                    successful_read = True
                    loads_data = True
                if needs_live_data and has_composition_evidence(refs):
                    composition_read = True
                if call.name in {"search_inforesource", "search_fund_content"}:
                    searches.update({r["evidence_id"]: r for r in refs if r["pointer"] == "/matches"})
                # Metadata added to model context is separate from the validated MCP result.
                self.model.add_result(call, compact_tool_result(result, refs))
        if successful_read:
            return await self.finish_reads(searches, turn_evidence)
        if needs_live_data:
            return self.finish(no_live_data, turn_evidence)
        raise AgentError("Достигнут лимит шагов модели; итоговый ответ не получен. Сузьте запрос.")
