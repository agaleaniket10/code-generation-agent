"""
Demo problem catalogue — practical data-processing tasks.

Each problem is a dict with:
  name             : short identifier used on the CLI
  description      : one-line summary shown in the menu
  problem_statement: full natural-language spec given to the solver
  test_cases       : pytest functions the solution must pass

Problems are intentionally practical (file I/O, data transformation)
rather than LeetCode-style puzzles. This demonstrates the agent on
tasks that resemble real engineering work.
"""

from typing import List, Dict

# ─────────────────────────────────────────────────────────────────────────────
# Problem 1 — CSV summary (used in smoke tests; included here for completeness)
# ─────────────────────────────────────────────────────────────────────────────
CSV_SUMMARY = {
    "name": "csv_summary",
    "description": "Parse a CSV file and return row count, column count, and column names",
    "problem_statement": """
Write a function called parse_csv_summary(filepath: str) -> dict that:
- reads a CSV file at the given filepath
- returns a dict with exactly these keys:
    row_count    : int  — number of data rows (excluding the header)
    column_count : int  — number of columns
    column_names : list — list of column header strings in order
""",
    "test_cases": r"""
def test_row_count(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("a,b,c\n1,2,3\n4,5,6\n")
    result = parse_csv_summary(str(f))
    assert result["row_count"] == 2

def test_column_count(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("a,b,c\n1,2,3\n")
    result = parse_csv_summary(str(f))
    assert result["column_count"] == 3

def test_column_names(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("name,age\nAlice,30\n")
    result = parse_csv_summary(str(f))
    assert result["column_names"] == ["name", "age"]

def test_empty_data(tmp_path):
    f = tmp_path / "empty.csv"
    f.write_text("x,y\n")
    result = parse_csv_summary(str(f))
    assert result["row_count"] == 0
    assert result["column_count"] == 2
""",
}

# ─────────────────────────────────────────────────────────────────────────────
# Problem 2 — Log file parser
# ─────────────────────────────────────────────────────────────────────────────
LOG_PARSER = {
    "name": "log_parser",
    "description": "Parse an application log file and return error/warning counts by level",
    "problem_statement": """
Write a function called parse_log_levels(filepath: str) -> dict that:
- reads a plain-text log file where each line starts with a level tag
  in square brackets, e.g. [INFO], [WARNING], [ERROR], [DEBUG]
- returns a dict mapping each level (uppercase string) to its line count
- lines that do not match the pattern are ignored
- if a level appears zero times it should NOT be included in the result

Example input lines:
    [INFO] Server started on port 8080
    [ERROR] Database connection failed
    [WARNING] Disk usage above 80%
    [INFO] Request received

Example output:
    {"INFO": 2, "ERROR": 1, "WARNING": 1}
""",
    "test_cases": r"""
def test_basic_counts(tmp_path):
    f = tmp_path / "app.log"
    f.write_text(
        "[INFO] started\n"
        "[ERROR] failed\n"
        "[INFO] done\n"
        "[WARNING] slow\n"
    )
    result = parse_log_levels(str(f))
    assert result["INFO"] == 2
    assert result["ERROR"] == 1
    assert result["WARNING"] == 1

def test_ignores_untagged_lines(tmp_path):
    f = tmp_path / "app.log"
    f.write_text(
        "[INFO] ok\n"
        "this line has no tag\n"
        "  also no tag\n"
    )
    result = parse_log_levels(str(f))
    assert result == {"INFO": 1}

def test_missing_level_not_in_result(tmp_path):
    f = tmp_path / "app.log"
    f.write_text("[DEBUG] trace\n")
    result = parse_log_levels(str(f))
    assert "INFO" not in result
    assert result.get("DEBUG") == 1

def test_empty_file(tmp_path):
    f = tmp_path / "empty.log"
    f.write_text("")
    result = parse_log_levels(str(f))
    assert result == {}
""",
}

# ─────────────────────────────────────────────────────────────────────────────
# Problem 3 — JSON transformer
# ─────────────────────────────────────────────────────────────────────────────
JSON_TRANSFORM = {
    "name": "json_transform",
    "description": "Flatten a nested JSON object into dot-notation keys",
    "problem_statement": """
Write a function called flatten_json(data: dict, separator: str = ".") -> dict that:
- takes a nested dictionary and returns a flat dictionary
- nested keys are joined with the separator
- list values are left as-is (do not recurse into lists)
- the original dict is not modified

Example:
    Input : {"user": {"name": "Alice", "address": {"city": "Sydney"}}, "age": 30}
    Output: {"user.name": "Alice", "user.address.city": "Sydney", "age": 30}
""",
    "test_cases": r"""
def test_simple_nesting():
    data = {"a": {"b": 1, "c": 2}}
    result = flatten_json(data)
    assert result == {"a.b": 1, "a.c": 2}

def test_deep_nesting():
    data = {"x": {"y": {"z": 42}}}
    result = flatten_json(data)
    assert result == {"x.y.z": 42}

def test_flat_dict_unchanged():
    data = {"name": "Alice", "age": 30}
    result = flatten_json(data)
    assert result == {"name": "Alice", "age": 30}

def test_custom_separator():
    data = {"a": {"b": 1}}
    result = flatten_json(data, separator="/")
    assert result == {"a/b": 1}

def test_list_values_preserved():
    data = {"tags": ["python", "ai"], "meta": {"count": 2}}
    result = flatten_json(data)
    assert result["tags"] == ["python", "ai"]
    assert result["meta.count"] == 2

def test_original_not_mutated():
    data = {"a": {"b": 1}}
    flatten_json(data)
    assert data == {"a": {"b": 1}}
""",
}

# ─────────────────────────────────────────────────────────────────────────────
# Problem 4 — Word frequency counter
# ─────────────────────────────────────────────────────────────────────────────
WORD_FREQUENCY = {
    "name": "word_frequency",
    "description": "Read a text file and return the top-N most frequent words",
    "problem_statement": """
Write a function called top_words(filepath: str, n: int = 10) -> list that:
- reads a plain-text file
- tokenises it into words by splitting on whitespace and stripping punctuation
  (characters that are not letters or digits) from both ends of each token
- converts all words to lowercase
- ignores empty tokens after stripping
- returns a list of (word, count) tuples sorted by count descending,
  then alphabetically ascending for ties
- returns at most n tuples
""",
    "test_cases": r"""
def test_basic(tmp_path):
    f = tmp_path / "text.txt"
    f.write_text("the cat sat on the mat the cat")
    result = top_words(str(f), n=3)
    assert result[0] == ("the", 3)
    assert result[1] == ("cat", 2)

def test_punctuation_stripped(tmp_path):
    f = tmp_path / "text.txt"
    f.write_text("hello, world! hello.")
    result = top_words(str(f), n=5)
    words = [w for w, _ in result]
    assert "hello" in words
    assert "world" in words
    assert "hello," not in words

def test_case_insensitive(tmp_path):
    f = tmp_path / "text.txt"
    f.write_text("Python python PYTHON")
    result = top_words(str(f), n=1)
    assert result[0] == ("python", 3)

def test_top_n_limit(tmp_path):
    f = tmp_path / "text.txt"
    f.write_text("a b c d e f g")
    result = top_words(str(f), n=3)
    assert len(result) == 3

def test_tie_sorted_alphabetically(tmp_path):
    f = tmp_path / "text.txt"
    f.write_text("banana apple cherry")
    result = top_words(str(f), n=3)
    words = [w for w, _ in result]
    assert words == sorted(words)
""",
}

# ─────────────────────────────────────────────────────────────────────────────
# Registry — ordered list used by the CLI menu
# ─────────────────────────────────────────────────────────────────────────────
PROBLEMS: List[Dict] = [
    CSV_SUMMARY,
    LOG_PARSER,
    JSON_TRANSFORM,
    WORD_FREQUENCY,
]

PROBLEMS_BY_NAME: Dict[str, Dict] = {p["name"]: p for p in PROBLEMS}
