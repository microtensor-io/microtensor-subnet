from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from typing import Any, Final

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

GRADER: Final[str] = "page_parsing"
EXTRACTION: Final[str] = "doc_extraction"
WEIGHTS: Final[dict[str, float]] = {
    "text": 0.35,
    "order": 0.15,
    "tables": 0.25,
    "equations": 0.15,
    "charts": 0.10,
}
SYSTEM_WEIGHTS: Final[dict[str, float]] = {"split": 0.15, "type": 0.15, "fields": 0.7}
FIELD_WEIGHTS: Final[dict[str, float]] = {"value": 0.5, "box": 0.3, "page": 0.2}
PASS_THRESHOLD: Final[float] = 0.85
SYSTEM_PASS_THRESHOLD: Final[float] = 0.70
CHART_TOLERANCE: Final[float] = 0.05
MIN_IOU: Final[float] = 0.5
MAX_QUOTE: Final[int] = 300
ORDER_MIN_CHARS: Final[int] = 12
ORDER_CUTOFF: Final[float] = 70.0
NEAR_WORD: Final[float] = 0.2
NEAR_WORD_MIN: Final[int] = 5
MAX_TREE_CELLS: Final[int] = 1_000_000
LOOP_TAIL: Final[int] = 300
LOOP_MAX_PERIOD: Final[int] = 200
LOOP_MIN_REPEATS: Final[int] = 3
CACHE_LIMIT: Final[int] = 4096
DATE_FORMATS: Final[tuple[str, ...]] = (
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%m/%d/%y",
    "%d/%m/%Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%b. %d, %Y",
    "%d %B %Y",
    "%d %b %Y",
    "%Y/%m/%d",
    "%m-%d-%Y",
    "%B %d %Y",
)
COMMENT = re.compile(r"<!--(.*?)-->", re.S)
HTML_TABLE = re.compile(r"<table\b.*?</table\s*>", re.S | re.I)
OPEN_TABLE = re.compile(r"<table\b", re.I)
CLOSE_TABLE = re.compile(r"</table\s*>", re.I)
DISPLAY_MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", re.S)
INLINE_MATH = re.compile(r"(?<![\\$])\$([^$\n]+?)\$(?!\$)|\\\((.+?)\\\)")
FENCE_LINE = re.compile(r"^\s*```", re.M)
PIPE_ROW = re.compile(r"^\s*\|.*\|\s*$")
PIPE_RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
TAG = re.compile(r"<[^>]+>")
MARKUP = re.compile(r"^\s{0,3}(#{1,6}\s+|>\s?)|[*_`~]+")
WORD = re.compile(r"\w+")
NUMBER = re.compile(r"[-+\u2212]?\(?\$?\d[\d,]*(?:\.\d+)?%?\)?")
LATEX_NOISE = re.compile(r"\\(?:left|right|displaystyle|textstyle|quad|qquad|[,;!:])|\s+")
FENCES = re.compile(r"^```[A-Za-z]*\s*|\s*```$")
POINTER = re.compile(r"/([^/]*)")
PUNCT_SPACE = re.compile(r"\s*([,.;:!?)\]}])\s*|\s*([(\[{])\s*")
CHECKED: Final[frozenset[str]] = frozenset({"true", "yes", "y", "x", "checked", "✓", "✗", "1"})
UNCHECKED: Final[frozenset[str]] = frozenset({"false", "no", "n", "unchecked", "", "0"})


@dataclass(frozen=True, slots=True)
class Settings:
    weights: Mapping[str, float] = field(default_factory=lambda: dict(WEIGHTS))
    pass_threshold: float = PASS_THRESHOLD
    system_weights: Mapping[str, float] = field(default_factory=lambda: dict(SYSTEM_WEIGHTS))
    field_weights: Mapping[str, float] = field(default_factory=lambda: dict(FIELD_WEIGHTS))
    system_pass_threshold: float = SYSTEM_PASS_THRESHOLD
    chart_tolerance: float = CHART_TOLERANCE

    @classmethod
    def from_grading(cls, grading: Mapping[str, Any] | None) -> Settings:
        found = grading or {}

        def scalar(key: str, default: float) -> float:
            value = found.get(key)
            return float(value) if isinstance(value, (int, float)) else default

        def weights(key: str, default: Mapping[str, float]) -> dict[str, float]:
            value = found.get(key)
            if not isinstance(value, Mapping):
                return dict(default)
            return {str(k): float(v) for k, v in value.items() if isinstance(v, (int, float))}

        return cls(
            weights=weights("weights", WEIGHTS),
            pass_threshold=scalar("pass_threshold", PASS_THRESHOLD),
            system_weights=weights("system_weights", SYSTEM_WEIGHTS),
            field_weights=weights("field_weights", FIELD_WEIGHTS),
            system_pass_threshold=scalar("system_pass_threshold", SYSTEM_PASS_THRESHOLD),
            chart_tolerance=scalar("chart_tolerance", CHART_TOLERANCE),
        )


@dataclass(frozen=True, slots=True)
class Verdict:
    score: float
    success: bool
    reason: str


@dataclass(frozen=True, slots=True)
class PageResult:
    valid: bool
    checks: Mapping[str, float]
    hallucination: float
    score: float
    looped: bool


@dataclass(frozen=True, slots=True)
class FileResult:
    valid: bool
    parsed: bool
    split: float
    type_accuracy: float
    value_f1: float
    box_f1: float
    page_f1: float
    predicted: int
    unsupported: int
    score: float


@dataclass(slots=True)
class Page:
    text: str
    blocks: list[str]
    tables: list[str]
    equations: list[str]
    charts: list[str]
    words: list[str]


@dataclass(slots=True)
class Node:
    label: str
    text: str = ""
    children: list[Node] = field(default_factory=list)


def _clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def text_of(output: Any) -> str:
    return output if isinstance(output, str) else ""


def _pipe_tables(lines: list[str]) -> tuple[list[str], list[str]]:
    kept: list[str] = []
    tables: list[str] = []
    index = 0
    while index < len(lines):
        if (
            PIPE_ROW.match(lines[index])
            and index + 1 < len(lines)
            and PIPE_RULE.match(lines[index + 1])
        ):
            end = index + 2
            while end < len(lines) and PIPE_ROW.match(lines[end]):
                end += 1
            tables.append("\n".join(lines[index:end]))
            kept.append("")
            index = end
            continue
        kept.append(lines[index])
        index += 1
    return kept, tables


def _words(text: str) -> list[str]:
    plain = TAG.sub(" ", COMMENT.sub(lambda m: " " + m.group(1) + " ", text))
    return WORD.findall(unicodedata.normalize("NFKC", plain).casefold())


def split_page(markdown: str) -> Page:
    words = _words(markdown)
    body = COMMENT.sub("\n", markdown)
    tables = HTML_TABLE.findall(body)
    body = HTML_TABLE.sub("\n\n", body)
    equations: list[str] = []

    def take(match: re.Match[str]) -> str:
        equations.append(next(g for g in match.groups() if g is not None))
        return " "

    body = DISPLAY_MATH.sub(take, body)
    body = INLINE_MATH.sub(take, body)
    lines, charts = _pipe_tables(body.split("\n"))
    blocks: list[str] = []
    current: list[str] = []
    for line in lines:
        if FENCE_LINE.match(line):
            continue
        stripped = _clean(TAG.sub(" ", MARKUP.sub(" ", line)))
        if stripped:
            current.append(stripped)
        elif current:
            blocks.append(" ".join(current))
            current = []
    if current:
        blocks.append(" ".join(current))
    return Page("\n".join(blocks), blocks, tables, equations, charts, words)


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root: Node | None = None
        self.stack: list[Node] = []
        self.broken = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "table":
            if self.stack:
                self.broken = True
                return
            self.root = Node("table")
            self.stack = [self.root]
        elif tag == "tr":
            if not self.stack or self.stack[-1].label != "table":
                self.broken = True
                return
            row = Node("tr")
            self.stack[-1].children.append(row)
            self.stack.append(row)
        elif tag in ("td", "th"):
            if not self.stack or self.stack[-1].label != "tr":
                self.broken = True
                return
            spans = dict(attrs)
            label = f"td:{spans.get('colspan') or 1}:{spans.get('rowspan') or 1}"
            cell = Node(label)
            self.stack[-1].children.append(cell)
            self.stack.append(cell)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag not in ("table", "tr", "td", "th"):
            return
        want = "td" if tag == "th" else tag
        if not self.stack or not self.stack[-1].label.startswith(want):
            self.broken = True
            return
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        if self.stack and self.stack[-1].label.startswith("td"):
            self.stack[-1].text += data


def parse_table(html: str) -> Node | None:
    parser = _TableParser()
    try:
        parser.feed(html)
        parser.close()
    except (AssertionError, ValueError):
        return None
    if parser.broken or parser.stack or parser.root is None:
        return None
    for row in parser.root.children:
        for cell in row.children:
            cell.text = _clean(cell.text)
    return parser.root


def _postorder(root: Node) -> tuple[list[Node], list[int]]:
    nodes: list[Node] = []
    leftmost: list[int] = []

    def walk(node: Node) -> int:
        first = -1
        for child in node.children:
            found = walk(child)
            if first < 0:
                first = found
        nodes.append(node)
        index = len(nodes) - 1
        leftmost.append(first if first >= 0 else index)
        return leftmost[index]

    walk(root)
    return nodes, leftmost


def _rename(a: Node, b: Node) -> float:
    if a.label != b.label:
        return 1.0
    if a.label.startswith("td"):
        return float(Levenshtein.normalized_distance(a.text, b.text))
    return 0.0


def tree_distance(first: Node, second: Node) -> float:
    a, la = _postorder(first)
    b, lb = _postorder(second)
    keys_a = sorted({left: i for i, left in enumerate(la)}.values())
    keys_b = sorted({left: j for j, left in enumerate(lb)}.values())
    tree = [[0.0] * len(b) for _ in range(len(a))]
    for i in keys_a:
        for j in keys_b:
            li, lj = la[i], lb[j]
            rows, cols = i - li + 2, j - lj + 2
            forest = [[0.0] * cols for _ in range(rows)]
            for x in range(1, rows):
                forest[x][0] = forest[x - 1][0] + 1
            for y in range(1, cols):
                forest[0][y] = forest[0][y - 1] + 1
            for x in range(1, rows):
                node_a = li + x - 1
                for y in range(1, cols):
                    node_b = lj + y - 1
                    if la[node_a] == li and lb[node_b] == lj:
                        forest[x][y] = min(
                            forest[x - 1][y] + 1,
                            forest[x][y - 1] + 1,
                            forest[x - 1][y - 1] + _rename(a[node_a], b[node_b]),
                        )
                        tree[node_a][node_b] = forest[x][y]
                    else:
                        px = la[node_a] - li
                        py = lb[node_b] - lj
                        forest[x][y] = min(
                            forest[x - 1][y] + 1,
                            forest[x][y - 1] + 1,
                            forest[px][py] + tree[node_a][node_b],
                        )
    return tree[len(a) - 1][len(b) - 1]


def _size(node: Node) -> int:
    return 1 + sum(_size(child) for child in node.children)


def _grid(node: Node) -> list[list[str]]:
    return [[f"{cell.label}|{cell.text}" for cell in row.children] for row in node.children]


def _grid_similarity(first: Node, second: Node) -> float:
    a, b = _grid(first), _grid(second)
    rows = max(len(a), len(b))
    if rows == 0:
        return 1.0
    total = 0.0
    for row in range(min(len(a), len(b))):
        total += fuzz.ratio("\t".join(a[row]), "\t".join(b[row])) / 100
    return total / rows


def teds(truth: Node, output: Node) -> float:
    n1, n2 = _size(truth), _size(output)
    if n1 * n2 > MAX_TREE_CELLS:
        return _grid_similarity(truth, output)
    return max(0.0, 1 - tree_distance(truth, output) / max(n1, n2))


def tables_score(truth: Sequence[str], output: Sequence[str]) -> float:
    true_trees = [tree for tree in (parse_table(t) for t in truth) if tree is not None]
    if not true_trees:
        return 1.0
    found = [tree for tree in (parse_table(t) for t in output) if tree is not None]
    pairs = sorted(
        (
            (teds(tree, other), i, j)
            for i, tree in enumerate(true_trees)
            for j, other in enumerate(found)
        ),
        key=lambda p: (-p[0], p[1], p[2]),
    )
    used_true: set[int] = set()
    used_found: set[int] = set()
    total = 0.0
    for score, i, j in pairs:
        if i in used_true or j in used_found:
            continue
        used_true.add(i)
        used_found.add(j)
        total += score
    return total / len(true_trees)


def text_score(truth: str, output: str) -> float:
    longest = max(len(truth), len(output))
    if longest == 0:
        return 1.0
    return 1 - float(Levenshtein.distance(truth, output)) / longest


def order_score(blocks: Sequence[str], output: str) -> float | None:
    wanted = [block for block in blocks if len(block) >= ORDER_MIN_CHARS]
    if len(wanted) < 2:
        return None
    places: list[tuple[int, int]] = []
    for index, block in enumerate(wanted):
        found = fuzz.partial_ratio_alignment(block, output, score_cutoff=ORDER_CUTOFF)
        if found is not None:
            places.append((index, found.dest_start))
    if len(places) < 2:
        return 0.0
    concordant = discordant = 0
    for x in range(len(places)):
        for y in range(x + 1, len(places)):
            step = places[y][1] - places[x][1]
            if step > 0:
                concordant += 1
            elif step < 0:
                discordant += 1
    pairs = len(places) * (len(places) - 1) / 2
    return ((concordant - discordant) / pairs + 1) / 2


def _latex(text: str) -> str:
    return LATEX_NOISE.sub("", text)


def equations_score(truth: Sequence[str], output: Sequence[str]) -> float:
    if not truth:
        return 1.0
    have = Counter(_latex(e) for e in output)
    matched = 0
    for equation in truth:
        key = _latex(equation)
        if have[key] > 0:
            have[key] -= 1
            matched += 1
    return matched / len(truth)


def number(text: str) -> float | None:
    raw = text.strip().replace("\u2212", "-").replace("$", "").replace(",", "").replace("%", "")
    negative = raw.startswith("(") and raw.endswith(")")
    raw = raw.strip("()")
    try:
        found = float(raw)
    except ValueError:
        return None
    return -found if negative else found


def _numbers(tables: Sequence[str]) -> list[float]:
    found: list[float] = []
    for table in tables:
        for line in table.split("\n"):
            if PIPE_RULE.match(line):
                continue
            for cell in line.strip().strip("|").split("|"):
                value = number(cell)
                if value is not None:
                    found.append(value)
    return found


def charts_score(truth: Sequence[str], output: Sequence[str], tolerance: float) -> float:
    expected = _numbers(truth)
    if not expected:
        return 1.0
    pool = sorted(_numbers(output))
    used = [False] * len(pool)
    matched = 0
    for value in expected:
        slack = tolerance * abs(value) + 1e-9
        best = -1
        for index, other in enumerate(pool):
            if used[index] or abs(other - value) > slack:
                continue
            if best < 0 or abs(other - value) < abs(pool[best] - value):
                best = index
        if best >= 0:
            used[best] = True
            matched += 1
    return matched / len(expected)


def hallucination(truth_words: Sequence[str], output_words: Sequence[str]) -> float:
    total = sum(len(word) for word in output_words)
    if total == 0:
        return 0.0
    left = Counter(truth_words)
    vocabulary = sorted(set(truth_words))
    invented = 0
    for word in output_words:
        if left[word] > 0:
            left[word] -= 1
            continue
        if len(word) >= NEAR_WORD_MIN and vocabulary:
            near = process.extractOne(
                word,
                vocabulary,
                scorer=Levenshtein.normalized_distance,
                score_cutoff=NEAR_WORD,
            )
            if near is not None:
                continue
        invented += len(word)
    return invented / total


def valid_markdown(output: str) -> bool:
    if not output.strip():
        return False
    if len(FENCE_LINE.findall(output)) % 2:
        return False
    if len(OPEN_TABLE.findall(output)) != len(CLOSE_TABLE.findall(output)):
        return False
    return all(parse_table(table) is not None for table in HTML_TABLE.findall(output))


def looped(output: str, truth: str = "") -> bool:
    tail = output.rstrip()[-(LOOP_TAIL + LOOP_MAX_PERIOD * LOOP_MIN_REPEATS) :]
    if len(tail) < LOOP_TAIL:
        return False
    for period in range(1, LOOP_MAX_PERIOD + 1):
        span = max(LOOP_TAIL, period * LOOP_MIN_REPEATS)
        if span > len(tail):
            break
        piece = tail[-span:]
        unit = piece[-period:]
        if piece == (unit * (span // period + 1))[-span:]:
            return any(ch.isalnum() for ch in unit) and not (truth and piece in truth)
    return False


def _truth_markdown(label: Mapping[str, Any]) -> str:
    found = label.get("markdown")
    if not isinstance(found, str):
        raise ValueError("the page label carries no markdown")
    return found


_page_cache: dict[str, PageResult] = {}
_file_cache: dict[str, FileResult] = {}


def _key(*parts: Any) -> str:
    raw = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _remember(cache: dict[str, Any], key: str, value: Any) -> None:
    if len(cache) >= CACHE_LIMIT:
        cache.clear()
    cache[key] = value


def page_result(output: Any, label: Mapping[str, Any], settings: Settings) -> PageResult:
    key = _key(output, label, settings.weights, settings.chart_tolerance)
    held = _page_cache.get(key)
    if held is not None:
        return held
    truth_md = _truth_markdown(label)
    raw = text_of(output)
    truth = split_page(truth_md)
    mine = split_page(raw)
    checks: dict[str, float] = {"text": text_score(truth.text, mine.text)}
    order = order_score(truth.blocks, mine.text)
    if order is not None:
        checks["order"] = order
    if truth.tables:
        checks["tables"] = tables_score(truth.tables, mine.tables)
    if truth.equations:
        checks["equations"] = equations_score(truth.equations, mine.equations)
    if truth.charts:
        checks["charts"] = charts_score(truth.charts, mine.charts, settings.chart_tolerance)
    invented = hallucination(truth.words, mine.words)
    valid = valid_markdown(raw)
    present = {name: settings.weights.get(name, 0.0) for name in checks}
    weight = sum(present.values())
    blended = sum(present[n] * checks[n] for n in checks) / weight if weight > 0 else 0.0
    score = round((1.0 if valid else 0.0) * (1 - invented) * blended, 6)
    found = PageResult(valid, checks, invented, score, looped(raw, truth_md))
    _remember(_page_cache, key, found)
    return found


def grade_page(output: Any, label: Mapping[str, Any], settings: Settings) -> Verdict:
    found = page_result(output, label, settings)
    if not found.valid:
        return Verdict(0.0, False, "the Markdown does not parse or a table is not well formed")
    parts = ", ".join(f"{name} {value:.2f}" for name, value in found.checks.items())
    reason = f"{parts}, invented {found.hallucination:.2f}"
    return Verdict(found.score, found.score >= settings.pass_threshold, reason)


def parse_output(output: Any) -> Any:
    if isinstance(output, Mapping):
        return output
    text = FENCES.sub("", text_of(output).strip())
    try:
        return json.loads(text)
    except ValueError:
        return None


def _path(path: str) -> str:
    text = path.strip()
    if text.startswith("/"):
        parts = [p.replace("~1", "/").replace("~0", "~") for p in POINTER.findall(text)]
        built = ""
        for part in parts:
            built += f"[{part}]" if part.isdigit() else (f".{part}" if built else part)
        return built
    return text


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = (float(v) for v in a)
    bx, by, bw, bh = (float(v) for v in b)
    width = min(ax + aw, bx + bw) - max(ax, bx)
    height = min(ay + ah, by + bh) - max(ay, by)
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    union = aw * ah + bw * bh - overlap
    return overlap / union if union > 0 else 0.0


def _box(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        return None
    if not all(0 <= float(v) <= 1 for v in value):
        return None
    return [float(v) for v in value]


def _citation(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or set(raw) != {"field_path", "page", "bbox", "quote"}:
        return None
    page = raw["page"]
    box = _box(raw["bbox"])
    if not isinstance(raw["field_path"], str) or box is None:
        return None
    if not isinstance(page, int) or isinstance(page, bool) or page < 1:
        return None
    if not isinstance(raw["quote"], str) or len(raw["quote"]) > MAX_QUOTE:
        return None
    return {"field_path": _path(raw["field_path"]), "page": page, "bbox": box}


@dataclass(slots=True)
class Segment:
    pages: tuple[int, ...]
    type: str
    data: Any
    citations: list[dict[str, Any]]


def _segments(parsed: Any) -> list[Segment] | None:
    if not isinstance(parsed, Mapping) or set(parsed) != {"segments"}:
        return None
    raw = parsed["segments"]
    if not isinstance(raw, list) or not raw:
        return None
    found: list[Segment] = []
    for entry in raw:
        if not isinstance(entry, Mapping) or set(entry) != {"pages", "type", "data", "citations"}:
            return None
        pages = entry["pages"]
        if not isinstance(pages, list) or not pages:
            return None
        if not all(isinstance(p, int) and not isinstance(p, bool) and p >= 1 for p in pages):
            return None
        if not isinstance(entry["type"], str) or not isinstance(entry["citations"], list):
            return None
        if entry["data"] is not None and not isinstance(entry["data"], Mapping):
            return None
        citations = [_citation(c) for c in entry["citations"]]
        if any(c is None for c in citations):
            return None
        found.append(
            Segment(
                tuple(pages),
                entry["type"],
                entry["data"],
                [c for c in citations if c is not None],
            )
        )
    return found


def _true_segments(label: Mapping[str, Any]) -> list[dict[str, Any]]:
    found = label.get("segments")
    if not isinstance(found, list) or not found:
        raise ValueError("the file label carries no segments")
    return [dict(s) for s in found if isinstance(s, Mapping)]


def _schemas(task: Mapping[str, Any]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for entry in task.get("types") or []:
        if isinstance(entry, Mapping) and isinstance(entry.get("name"), str):
            found[entry["name"]] = entry.get("schema")
    return found


def _page_count(task: Mapping[str, Any], truth: Sequence[Mapping[str, Any]]) -> int:
    pages = task.get("pages")
    if isinstance(pages, list) and pages:
        return len(pages)
    return max(int(p) for s in truth for p in s.get("pages") or [0])


def _schema_valid(data: Any, schema: Any) -> bool:
    if not isinstance(schema, Mapping):
        return False
    try:
        validator = Draft202012Validator(dict(schema))
        return not any(True for _ in validator.iter_errors(data))
    except SchemaError:
        return False


def _covers(segments: Sequence[Segment], pages: int) -> bool:
    flat = [p for s in segments for p in s.pages]
    if flat != list(range(1, pages + 1)):
        return False
    return all(list(s.pages) == list(range(s.pages[0], s.pages[-1] + 1)) for s in segments)


def _norm_text(value: str, normalizers: Sequence[str]) -> str:
    text = _clean(value)
    if "case_insensitive" in normalizers:
        text = text.casefold()
    if "punctuation_spacing" in normalizers:
        text = PUNCT_SPACE.sub(lambda m: m.group(1) or m.group(2), text)
    if "optional_terminal_punctuation" in normalizers:
        text = text.rstrip(".;:,")
    return text


def _date(text: str) -> datetime | None:
    cleaned = _clean(text)
    for form in DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, form)
        except ValueError:
            continue
    return None


def _flag(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().casefold()
        if lowered in CHECKED:
            return True
        if lowered in UNCHECKED:
            return False
    return None


def same_value(predicted: Any, expected: Any, rule: Mapping[str, Any]) -> bool:
    normalizers = [str(n) for n in rule.get("normalizers") or []]
    if expected is None:
        return False
    if isinstance(expected, bool):
        if predicted is None:
            return expected is False and "null_equals_false" in normalizers
        return _flag(predicted) is expected
    if isinstance(expected, (int, float)):
        if isinstance(predicted, bool):
            return False
        found = float(predicted) if isinstance(predicted, (int, float)) else number(str(predicted))
        return found is not None and abs(found - float(expected)) <= 1e-6 * max(
            1.0, abs(float(expected))
        )
    if predicted is None or isinstance(predicted, (Mapping, list)):
        return False
    wanted, given = str(expected), str(predicted)
    if "lenient_date" in normalizers:
        a, b = _date(wanted), _date(given)
        if a is not None and b is not None:
            return a.date() == b.date()
    return _norm_text(given, normalizers) == _norm_text(wanted, normalizers)


def _key_of(item: Any, keys: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(item, Mapping):
        return (json.dumps(item, sort_keys=True, default=str),)
    return tuple(_clean(str(item.get(k, ""))).casefold() for k in keys)


def _align(predicted: list[Any], expected: list[Any], structural: str) -> list[Any]:
    if not structural.startswith("match_by:"):
        return predicted
    keys = [k.strip() for k in structural.split(":", 1)[1].split(",") if k.strip()]
    slots: list[Any] = [None] * len(expected)
    taken = [False] * len(expected)
    extra: list[Any] = []
    wanted = [_key_of(item, keys) for item in expected]
    for item in predicted:
        key = _key_of(item, keys)
        spot = next((i for i, w in enumerate(wanted) if w == key and not taken[i]), -1)
        if spot < 0:
            extra.append(item)
            continue
        taken[spot] = True
        slots[spot] = item
    return slots + extra


def leaves(
    value: Any, rules: Mapping[str, Any], expected: Any = None, prefix: str = ""
) -> dict[str, Any]:
    if isinstance(value, Mapping):
        found: dict[str, Any] = {}
        known = expected if isinstance(expected, Mapping) else {}
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            found.update(leaves(child, rules, known.get(key), path))
        return found
    if isinstance(value, list):
        rule = rules.get(prefix)
        structural = str(rule.get("structural") or "") if isinstance(rule, Mapping) else ""
        theirs = expected if isinstance(expected, list) else []
        ordered = _align(list(value), theirs, structural) if theirs else list(value)
        found = {}
        for index, child in enumerate(ordered):
            if child is None and index < len(theirs):
                continue
            other = theirs[index] if index < len(theirs) else None
            found.update(leaves(child, rules, other, f"{prefix}[{index}]"))
        return found
    return {prefix: value}


def _instances(evidence: Sequence[Mapping[str, Any]]) -> tuple[list[Any], list[list[Any]]]:
    single: list[Any] = []
    groups: list[list[Any]] = []
    coarse = [e for e in evidence if e.get("coarse") and _box(e.get("bbox"))]
    lines = [e for e in evidence if not e.get("coarse") and _box(e.get("bbox"))]
    held: list[list[Any]] = [[] for _ in coarse]
    for line in lines:
        if line.get("layer"):
            single.append(line)
            continue
        x, y, w, h = line["bbox"]
        middle = (x + w / 2, y + h / 2)
        home = next(
            (
                i
                for i, c in enumerate(coarse)
                if c.get("page") == line.get("page")
                and c["bbox"][0] <= middle[0] <= c["bbox"][0] + c["bbox"][2]
                and c["bbox"][1] <= middle[1] <= c["bbox"][1] + c["bbox"][3]
            ),
            -1,
        )
        if home < 0:
            groups.append([line])
        else:
            held[home].append(line)
    single.extend(coarse)
    groups.extend(group for group in held if group)
    return single, groups


def _grounded(rule: Mapping[str, Any], cited: Sequence[Mapping[str, Any]]) -> tuple[bool, bool]:
    evidence = [e for e in rule.get("evidence") or [] if isinstance(e, Mapping)]
    located = [e for e in evidence if e.get("page") is not None]
    if not located:
        return True, True
    pages = {e.get("page") for e in located}
    on_page = any(c["page"] in pages for c in cited)

    def hit(entry: Mapping[str, Any]) -> bool:
        return any(
            c["page"] == entry.get("page") and _iou(c["bbox"], entry["bbox"]) >= MIN_IOU
            for c in cited
        )

    single, groups = _instances(located)
    boxed = any(hit(e) for e in single) or any(all(hit(e) for e in g) for g in groups)
    return boxed, on_page


def _f1(hits: int, predicted: int, true: int) -> float:
    if predicted + true == 0:
        return 1.0
    return 2 * hits / (predicted + true)


def file_result(
    output: Any, label: Mapping[str, Any], task: Mapping[str, Any], settings: Settings
) -> FileResult:
    key = _key(output, label, task.get("types"), settings.system_weights, settings.field_weights)
    held = _file_cache.get(key)
    if held is not None:
        return held
    truth = _true_segments(label)
    true_values = sum(
        1
        for segment in truth
        for value in leaves(segment.get("data") or {}, segment.get("rules") or {}).values()
        if value is not None
    )
    segments = _segments(parse_output(output))
    if segments is None:
        found = FileResult(False, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0)
        _remember(_file_cache, key, found)
        return found
    schemas = _schemas(task)
    names = set(schemas)
    valid = _covers(segments, _page_count(task, truth))
    for segment in segments:
        if segment.type == "other":
            valid = valid and segment.data is None
        elif segment.type not in names or segment.data is None:
            valid = False
        else:
            valid = valid and _schema_valid(segment.data, schemas[segment.type])
    wanted = {tuple(int(p) for p in s.get("pages") or []): s for s in truth}
    matched = [s for s in segments if s.pages in wanted]
    typed = [s for s in matched if s.type == str(wanted[s.pages].get("type"))]
    split = _f1(len(matched), len(segments), len(truth))
    typing = len(typed) / len(truth)
    predicted = hits = boxes = pages = unsupported = 0
    for segment in segments:
        truth_segment = wanted.get(segment.pages) if segment in typed else None
        rules = (truth_segment or {}).get("rules") or {}
        expected = (truth_segment or {}).get("data") or {}
        mine = leaves(segment.data or {}, rules, expected)
        theirs = leaves(expected, rules) if truth_segment is not None else {}
        filled_paths = {path for path, value in mine.items() if value is not None}
        for path, want in theirs.items():
            rule = rules.get(path) or {}
            nullable = want is False and "null_equals_false" in (rule.get("normalizers") or [])
            if nullable and mine.get(path) is None and path not in filled_paths:
                predicted += 1
                hits += 1
                boxes += 1
                pages += 1
        for path in filled_paths:
            predicted += 1
            if truth_segment is None:
                continue
            want = theirs.get(path)
            if want is None:
                unsupported += 1
                continue
            rule = rules.get(path) or {}
            if not same_value(mine[path], want, rule):
                continue
            hits += 1
            cited = [c for c in segment.citations if c["field_path"] == path]
            boxed, on_page = _grounded(rule, cited)
            boxes += int(boxed)
            pages += int(on_page)
    value_f1 = _f1(hits, predicted, true_values)
    box_f1 = _f1(boxes, predicted, true_values)
    page_f1 = _f1(pages, predicted, true_values)
    weights = settings.field_weights
    fields = (
        weights.get("value", 0.0) * value_f1
        + weights.get("box", 0.0) * box_f1
        + weights.get("page", 0.0) * page_f1
    )
    parts = settings.system_weights
    blended = (
        parts.get("split", 0.0) * split
        + parts.get("type", 0.0) * typing
        + parts.get("fields", 0.0) * fields
    )
    score = round(blended if valid else 0.0, 6)
    found = FileResult(
        valid,
        True,
        split,
        typing,
        value_f1,
        box_f1,
        page_f1,
        predicted,
        unsupported,
        score,
    )
    _remember(_file_cache, key, found)
    return found


def grade_file(
    output: Any, label: Mapping[str, Any], task: Mapping[str, Any], settings: Settings
) -> Verdict:
    found = file_result(output, label, task, settings)
    if not found.parsed:
        return Verdict(0.0, False, "the output does not fit the output schema")
    if not found.valid:
        return Verdict(0.0, False, "the segments do not cover the file or a data object is invalid")
    reason = (
        f"split {found.split:.2f}, type {found.type_accuracy:.2f}, value {found.value_f1:.2f}, "
        f"box {found.box_f1:.2f}, page {found.page_f1:.2f}"
    )
    return Verdict(found.score, found.score >= settings.system_pass_threshold, reason)


def is_file(label: Mapping[str, Any]) -> bool:
    return "segments" in label


def grade(
    output: Any,
    label: Mapping[str, Any],
    task: Mapping[str, Any],
    grading: Mapping[str, Any] | None = None,
) -> Verdict:
    settings = Settings.from_grading(grading)
    if is_file(label):
        return grade_file(output, label, task, settings)
    return grade_page(output, label, settings)
