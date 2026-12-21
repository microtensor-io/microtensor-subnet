from __future__ import annotations

import html
import re
import statistics
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Final, TypeAlias

from latex2mathml.converter import convert_to_element
from rapidfuzz import fuzz

from microtensor_subnet.validator import docparse

BOX_WEIGHT: Final[float] = 0.15
BOX_IOU: Final[float] = 0.5
BOX_SCALE: Final[float] = 1000.0
CHART_RELATIVE: Final[float] = 0.02
CHART_ABSOLUTE: Final[float] = 0.1
CHECKBOX_MATCH: Final[float] = 90.0
BOXES: Final[str] = "boxes"
MATH_GROUPS: Final[frozenset[str]] = frozenset({"math", "mrow", "mstyle"})
MATH_SPACES: Final[frozenset[str]] = frozenset({"mspace"})
MathNode: TypeAlias = tuple[str, str, tuple["MathNode", ...]]
COMPONENTS: Final[tuple[str, ...]] = (
    "text",
    "order",
    "tables",
    "charts",
    "math",
    "forms",
    "formatting",
    "furniture",
    BOXES,
    "pairs",
)
BOX = re.compile(r"<!--\s*box\s*:(.*?)-->", re.S | re.I)
LEAD_BOX = re.compile(r"\A\s*<!--\s*box\s*:(.*?)-->", re.S | re.I)
BOX_NOTE = re.compile(r"\A\s*box\s*:", re.I)
FURNITURE = re.compile(r"<!--\s*(?:header|footer|page)\s*:(.*?)-->", re.S | re.I)
BLANK = re.compile(r"\n[ \t]*\n")
CHECKBOX = re.compile(r"^[ \t]*(?:[-*+][ \t]+)?\[([ xX])\][ \t]+(.+?)[ \t]*$", re.M)
HEADING = re.compile(r"^[ \t]{0,3}(#{1,6})[ \t]+(.+?)[ \t#]*$", re.M)
SPAN = re.compile(r"<(del|u)>(.*?)</\1\s*>", re.S | re.I)
ROW_END = re.compile(r"</tr\s*>", re.I)
CELL_END = re.compile(r"</t[dh]\s*>", re.I)

Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class Settings:
    components: tuple[str, ...]
    box_weight: float = BOX_WEIGHT
    box_iou: float = BOX_IOU
    box_scale: float = BOX_SCALE
    relative: float = CHART_RELATIVE
    absolute: float = CHART_ABSOLUTE
    pass_threshold: float = docparse.PASS_THRESHOLD

    @classmethod
    def from_grading(cls, grading: Mapping[str, Any] | None) -> Settings:
        found = grading or {}
        listed = found.get("components")
        names = listed if isinstance(listed, (list, tuple)) else ()
        held = found.get("chart_tolerance")
        tolerance: Mapping[str, Any] = held if isinstance(held, Mapping) else {}
        return cls(
            components=tuple(str(name) for name in names if str(name) in COMPONENTS),
            box_weight=_number(found, "box_weight", BOX_WEIGHT),
            box_iou=_number(found, "box_iou", BOX_IOU),
            box_scale=_number(found, "box_scale", BOX_SCALE),
            relative=_number(tolerance, "relative", CHART_RELATIVE),
            absolute=_number(tolerance, "absolute", CHART_ABSOLUTE),
            pass_threshold=_number(found, "pass_threshold", docparse.PASS_THRESHOLD),
        )


@dataclass(frozen=True, slots=True)
class Block:
    text: str
    box: Box | None


@dataclass(frozen=True, slots=True)
class Table:
    markup: str
    chart: bool


@dataclass(frozen=True, slots=True)
class PageScore:
    checks: Mapping[str, float]
    score: float


def _number(found: Mapping[str, Any], key: str, default: float) -> float:
    value = found.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value)


def uses(grading: Mapping[str, Any] | None) -> bool:
    if not isinstance(grading, Mapping):
        return False
    listed = grading.get("components")
    return isinstance(listed, (list, tuple)) and bool(listed)


def norm(text: str) -> str:
    plain = docparse.TAG.sub(" ", text)
    return " ".join(unicodedata.normalize("NFKC", plain).casefold().split())


def box_of(raw: str, scale: float = BOX_SCALE) -> Box | None:
    parts = raw.split(",")
    if len(parts) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(part.strip()) for part in parts)
    except ValueError:
        return None
    if not (0 <= x0 < x1 <= scale and 0 <= y0 < y1 <= scale):
        return None
    return x0, y0, x1, y1


def blocks_of(markdown: str, scale: float = BOX_SCALE) -> list[Block]:
    body = FURNITURE.sub("\n\n", markdown)
    found: list[Block] = []
    waiting: Box | None = None
    for chunk in BLANK.split(body):
        lead = LEAD_BOX.match(chunk)
        box = box_of(lead.group(1), scale) if lead else None
        text = BOX.sub("", chunk).strip()
        if not docparse.COMMENT.sub("", text).strip():
            if lead:
                waiting = box
            continue
        if lead is None:
            box = waiting
        waiting = None
        found.append(Block(text, box))
    return found


def _tables(markdown: str) -> list[Table]:
    found: list[Table] = []
    for block in blocks_of(markdown):
        text = docparse.COMMENT.sub("", block.text)
        matches = list(docparse.HTML_TABLE.finditer(text))
        if not matches:
            continue
        titled = bool(norm(text[: matches[0].start()]))
        found.extend(Table(match.group(0), titled) for match in matches)
    return found


def _pipe_html(table: str) -> str:
    rows: list[str] = []
    lines = [line for line in table.split("\n") if line.strip()]
    for index, line in enumerate(lines):
        if docparse.PIPE_RULE.match(line):
            continue
        tag = "th" if index == 0 else "td"
        cells = [html.escape(cell.strip()) for cell in line.strip().strip("|").split("|")]
        rows.append("<tr>" + "".join(f"<{tag}>{cell}</{tag}>" for cell in cells) + "</tr>")
    return "<table>" + "".join(rows) + "</table>"


def output_tables(markdown: str) -> list[str]:
    page = docparse.split_page(markdown)
    return [*page.tables, *(_pipe_html(table) for table in page.charts)]


class _Cells(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[tuple[bool, int, int]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        name = tag.lower()
        if name == "tr":
            self.rows.append([])
        elif name in ("td", "th") and self.rows:
            spans = dict(attrs)
            self.rows[-1].append(
                (name == "th", _span(spans.get("colspan")), _span(spans.get("rowspan")))
            )


def _span(value: str | None) -> int:
    text = (value or "").strip()
    return max(1, int(text)) if text.isdigit() else 1


def shape(table: str) -> tuple[int, tuple[tuple[tuple[int, int], ...], ...]]:
    parser = _Cells()
    try:
        parser.feed(table)
        parser.close()
    except (AssertionError, ValueError):
        return 0, ()
    rows = [row for row in parser.rows if row]
    columns = max((sum(cell[1] for cell in row) for row in rows), default=0)
    header: list[tuple[tuple[int, int], ...]] = []
    for row in rows:
        if not all(cell[0] for cell in row):
            break
        header.append(tuple((cell[1], cell[2]) for cell in row))
    return columns, tuple(header)


def _matched(
    truth: Sequence[docparse.Node | None], found: Sequence[docparse.Node | None]
) -> dict[int, tuple[int, float]]:
    pairs = sorted(
        (
            (docparse.teds(tree, other), i, j)
            for i, tree in enumerate(truth)
            if tree is not None
            for j, other in enumerate(found)
            if other is not None
        ),
        key=lambda pair: (-pair[0], pair[1], pair[2]),
    )
    used: set[int] = set()
    chosen: dict[int, tuple[int, float]] = {}
    for value, i, j in pairs:
        if i in chosen or j in used:
            continue
        chosen[i] = (j, value)
        used.add(j)
    return chosen


def _values(tree: docparse.Node) -> list[float]:
    found: list[float] = []
    for row in tree.children:
        for cell in row.children:
            value = docparse.number(cell.text)
            if value is not None:
                found.append(value)
    return found


def chart_score(truth: Sequence[float], output: Sequence[float], settings: Settings) -> float:
    pool = list(output)
    used = [False] * len(pool)
    matched = 0
    for value in truth:
        slack = max(settings.relative * abs(value), settings.absolute) + 1e-9
        best = -1
        for index, other in enumerate(pool):
            if used[index] or abs(other - value) > slack:
                continue
            if best < 0 or abs(other - value) < abs(pool[best] - value):
                best = index
        if best >= 0:
            used[best] = True
            matched += 1
    extra = len(pool) - matched
    return max(0, matched - extra) / len(truth)


def _table_checks(
    truth_md: str, raw: str, settings: Settings
) -> tuple[float | None, float | None, list[Table], list[str]]:
    truth = _tables(truth_md)
    mine = output_tables(raw)
    if not truth:
        return None, None, truth, mine
    trees = [docparse.parse_table(table.markup) for table in truth]
    found = [docparse.parse_table(table) for table in mine]
    chosen = _matched(trees, found)
    plain: list[float] = []
    charts: list[float] = []
    for index, (table, tree) in enumerate(zip(truth, trees, strict=True)):
        if tree is None:
            continue
        hit = chosen.get(index)
        if not table.chart:
            plain.append(hit[1] if hit is not None else 0.0)
            continue
        expected = _values(tree)
        if not expected:
            continue
        other = found[hit[0]] if hit is not None else None
        charts.append(0.0 if other is None else chart_score(expected, _values(other), settings))
    tables = statistics.fmean(plain) if plain else None
    chart = statistics.fmean(charts) if charts else None
    return tables, chart, truth, mine


def _lines(markdown: str) -> list[str]:
    body = docparse.COMMENT.sub("\n", markdown)
    body = CELL_END.sub(" ", ROW_END.sub("\n", body))
    return [line for line in (norm(raw) for raw in body.split("\n")) if line]


def _checkboxes(markdown: str) -> list[tuple[bool, str]]:
    body = docparse.COMMENT.sub("\n", markdown)
    return [(match.group(1) != " ", norm(match.group(2))) for match in CHECKBOX.finditer(body)]


def forms_score(truth_md: str, raw: str, fields: Any) -> float | None:
    wanted = _checkboxes(truth_md)
    have = _checkboxes(raw)
    taken = [False] * len(have)
    hits = 0
    for state, label in wanted:
        best, best_ratio = -1, CHECKBOX_MATCH
        for index, (other_state, other) in enumerate(have):
            if taken[index] or other_state != state:
                continue
            ratio = fuzz.ratio(label, other)
            if ratio >= best_ratio:
                best, best_ratio = index, ratio
        if best >= 0:
            taken[best] = True
            hits += 1
    total = len(wanted)
    lines = _lines(raw)
    for entry in fields if isinstance(fields, list) else []:
        if not isinstance(entry, Mapping):
            continue
        value = entry.get("value")
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            continue
        name, wanted_value = norm(str(entry.get("name") or "")), norm(str(value))
        if not wanted_value:
            continue
        total += 1
        hits += int(any(name in line and wanted_value in line for line in lines))
    return hits / total if total else None


def _spans(markdown: str) -> Counter[tuple[str, str]]:
    body = docparse.COMMENT.sub("\n", markdown)
    found: Counter[tuple[str, str]] = Counter()
    for match in SPAN.finditer(body):
        text = norm(match.group(2))
        if text:
            found[(match.group(1).lower(), text)] += 1
    for match in HEADING.finditer(body):
        text = norm(match.group(2))
        if text:
            found[(f"h{len(match.group(1))}", text)] += 1
    return found


def formatting_score(truth_md: str, raw: str) -> float | None:
    truth = _spans(truth_md)
    if not truth:
        return None
    mine = _spans(raw)
    hits = sum((truth & mine).values())
    return 2 * hits / (sum(truth.values()) + sum(mine.values()))


def furniture_score(truth_md: str, raw: str) -> float | None:
    wanted = [norm(value) for value in FURNITURE.findall(truth_md)]
    wanted = [value for value in wanted if value]
    if not wanted:
        return None
    notes = [norm(note) for note in docparse.COMMENT.findall(raw) if not BOX_NOTE.match(note)]
    return sum(1 for value in wanted if any(value in note for note in notes)) / len(wanted)


def iou(a: Box, b: Box) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def boxes_score(truth_md: str, raw: str, settings: Settings) -> float | None:
    truth = [b.box for b in blocks_of(truth_md, settings.box_scale) if b.box is not None]
    if not truth:
        return None
    mine = [b.box for b in blocks_of(raw, settings.box_scale) if b.box is not None]
    pairs = sorted(
        (
            (overlap, i, j)
            for i, want in enumerate(truth)
            for j, have in enumerate(mine)
            if (overlap := iou(want, have)) >= settings.box_iou
        ),
        key=lambda pair: (-pair[0], pair[1], pair[2]),
    )
    used_truth: set[int] = set()
    used_mine: set[int] = set()
    for _, i, j in pairs:
        if i in used_truth or j in used_mine:
            continue
        used_truth.add(i)
        used_mine.add(j)
    return len(used_truth) / len(truth)


def pairs_score(truth: Sequence[Table], mine: Sequence[str], pair: Any) -> float | None:
    if not isinstance(pair, Mapping) or not truth:
        return None
    index = pair.get("table", 0)
    if isinstance(index, bool) or not isinstance(index, int):
        return None
    if not -len(truth) <= index < len(truth):
        return None
    wanted = shape(truth[index].markup)
    return 1.0 if any(shape(table) == wanted for table in mine) else 0.0


def _math_tree(element: Any) -> MathNode | None:
    tag = str(element.tag).rsplit("}", 1)[-1]
    if tag in MATH_SPACES:
        return None
    children: list[MathNode] = []
    for child in element:
        found = _math_tree(child)
        if found is None:
            continue
        if tag in MATH_GROUPS and found[0] == "mrow":
            children.extend(found[2])
        else:
            children.append(found)
    if tag in MATH_GROUPS:
        return children[0] if len(children) == 1 else ("mrow", "", tuple(children))
    return (tag, (element.text or "").strip(), tuple(children))


def math_form(latex: str) -> MathNode | None:
    try:
        return _math_tree(convert_to_element(latex))
    except Exception:
        return None


def math_score(truth: Sequence[str], output: Sequence[str]) -> float:
    if not truth:
        return 1.0
    keys = [docparse.LATEX_NOISE.sub("", equation) for equation in output]
    free = Counter(keys)
    missed: list[str] = []
    matched = 0
    for equation in truth:
        key = docparse.LATEX_NOISE.sub("", equation)
        if free[key] > 0:
            free[key] -= 1
            matched += 1
        else:
            missed.append(equation)
    if missed:
        rest: list[str] = []
        for equation, key in zip(output, keys, strict=True):
            if free[key] > 0:
                free[key] -= 1
                rest.append(equation)
        forms = Counter(form for form in map(math_form, rest) if form is not None)
        for equation in missed:
            form = math_form(equation)
            if form is not None and forms[form] > 0:
                forms[form] -= 1
                matched += 1
    return matched / len(truth)


def _truth(label: Mapping[str, Any]) -> str:
    found = label.get("markdown")
    if not isinstance(found, str):
        raise ValueError("the page label carries no markdown")
    return found


def score_page(output: Any, label: Mapping[str, Any], settings: Settings) -> PageScore:
    truth_md = _truth(label)
    raw = docparse.text_of(output)
    wanted = set(settings.components)
    found: dict[str, float | None] = {}
    if wanted & {"text", "order", "math"}:
        truth = docparse.split_page(truth_md)
        mine = docparse.split_page(raw)
        if "text" in wanted and truth.text:
            found["text"] = docparse.text_score(truth.text, mine.text)
        if "order" in wanted:
            found["order"] = docparse.order_score(truth.blocks, mine.text)
        if "math" in wanted and truth.equations:
            found["math"] = math_score(truth.equations, mine.equations)
    if wanted & {"tables", "charts", "pairs"}:
        tables, charts, truth_tables, mine_tables = _table_checks(truth_md, raw, settings)
        found["tables"] = tables
        found["charts"] = charts
        found["pairs"] = pairs_score(truth_tables, mine_tables, label.get("pair"))
    if "forms" in wanted:
        found["forms"] = forms_score(truth_md, raw, label.get("fields"))
    if "formatting" in wanted:
        found["formatting"] = formatting_score(truth_md, raw)
    if "furniture" in wanted:
        found["furniture"] = furniture_score(truth_md, raw)
    if BOXES in wanted:
        found[BOXES] = boxes_score(truth_md, raw, settings)
    checks = {
        name: round(held, 6)
        for name in settings.components
        if (held := found.get(name)) is not None
    }
    others = [value for name, value in checks.items() if name != BOXES]
    if BOXES in checks and others:
        weight = min(1.0, max(0.0, settings.box_weight))
        score = weight * checks[BOXES] + (1 - weight) * statistics.fmean(others)
    elif BOXES in checks:
        score = checks[BOXES]
    elif others:
        score = statistics.fmean(others)
    else:
        score = 0.0 if raw.strip() else 1.0
    return PageScore(checks, round(score, 6))


def grade(
    output: Any, label: Mapping[str, Any], grading: Mapping[str, Any] | None
) -> docparse.Verdict:
    settings = Settings.from_grading(grading)
    found = score_page(output, label, settings)
    reason = ", ".join(f"{name} {value:.2f}" for name, value in found.checks.items())
    return docparse.Verdict(
        found.score, found.score >= settings.pass_threshold, reason or "nothing to score"
    )


def words(markdown: str) -> list[str]:
    return docparse.split_page(BOX.sub(" ", markdown)).words


def invented(output: Any, label: Mapping[str, Any]) -> tuple[float, int]:
    mine = words(docparse.text_of(output))
    total = sum(len(word) for word in mine)
    if total == 0:
        return 0.0, 0
    return docparse.hallucination(words(_truth(label)), mine) * total, total


def boxed_blocks(output: Any, scale: float = BOX_SCALE) -> tuple[int, int]:
    found = blocks_of(docparse.text_of(output), scale)
    return sum(1 for block in found if block.box is not None), len(found)
