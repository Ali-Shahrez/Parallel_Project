"""
Pure, stateless conversion helpers shared by the parser, the CLI, and the
query engine.

Why a dedicated module
----------------------
The MOT CSVs are real, messy, public data. Empty cells, trailing whitespace,
mixed case, optional fields, and the occasional malformed value all show up.
We want exactly one place that decides what a "clean" make string or a
"clean" mileage integer looks like — so that:

  * The parser produces records in the same canonical form every time.
  * The CLI normalizes user input *the same way*, guaranteeing that
    ``search make=bmw`` matches the records the parser stored as ``"BMW"``.
  * The analyzer's bucket math operates on values it can trust.

Every function here is pure (no I/O, no global state) and returns ``None``
on un-parseable input rather than raising. Callers decide whether a missing
field is fatal for their specific use case — the parser, for instance,
treats a missing ``test_id`` as a hard skip but a missing
``cylinder_capacity`` as acceptable.
"""

from __future__ import annotations

from datetime import date, datetime


# ---------------------------------------------------------------------------
# String normalization
# ---------------------------------------------------------------------------

def norm_text(value: object | None) -> str:
    """
    Canonicalize a free-text field (make, model, colour, fuel_type, ...).

    Strategy:
      * ``None`` or all-whitespace → empty string. We keep these as ``""``
        rather than ``None`` for *text* fields specifically because string
        equality on ``""`` is well-defined and the query engine's filter
        loop does not have to special-case missing strings.
      * Non-string input is coerced via ``str()``. This is deliberate: when
        pandas loads a CSV, an all-numeric model column like ``"207"`` may
        be inferred as ``int``. We want the same canonical form whether
        the row arrived through pandas, the stdlib ``csv`` module, or
        hand-built test data.
      * NaN sentinels from pandas (``float('nan')``) are treated as missing.
      * Outer whitespace stripped.
      * Inner whitespace collapsed (one or more spaces → one space) so that
        ``"3   SERIES"`` and ``"3 SERIES"`` match.
      * Upper-cased — the source data is already upper-case in the vast
        majority of rows, and matching the dominant convention is cheaper
        than case-insensitive comparison at scan time.
    """
    if value is None:
        return ""
    if isinstance(value, float):
        # pandas uses NaN as the missing-value sentinel; NaN != NaN.
        if value != value:
            return ""
        value = str(value)
    elif not isinstance(value, str):
        value = str(value)
    stripped = value.strip()
    if not stripped:
        return ""
    # collapse runs of whitespace without importing the regex module — this
    # is a hot path during ingestion of millions of rows
    if "  " in stripped or "\t" in stripped:
        stripped = " ".join(stripped.split())
    return stripped.upper()


def norm_postcode_area(value: str | None) -> str:
    """
    Canonicalize a UK postcode-area prefix (e.g. 'B', 'PO', 'WF').

    Spec says the field contains only the alphabetic prefix of the testing
    centre's postcode. We trust that but still uppercase + strip in case a
    row has lower-case data or stray whitespace.
    """
    return norm_text(value)


# ---------------------------------------------------------------------------
# Numeric normalization
# ---------------------------------------------------------------------------

def parse_int(value: str | None, *, allow_negative: bool = True) -> int | None:
    """
    Parse a possibly-blank, possibly-decorated integer string.

    Returns ``None`` for empty / unparseable input. Accepts a leading sign
    by default; pass ``allow_negative=False`` to reject negatives (useful
    for fields like ``cylinder_capacity`` where a negative value is
    nonsense, but *not* for ``test_mileage`` where the spec explicitly
    asks us to handle a "under -1 miles" query).
    """
    if value is None:
        return None
    s = value.strip()
    if not s:
        return None
    # Fast path: pure digits or signed digits. Avoids the slower exception
    # path for the common case during multi-million-row ingestion.
    if s[0] in "+-":
        if not s[1:].isdigit():
            return None
    elif not s.isdigit():
        return None
    try:
        n = int(s)
    except ValueError:
        return None
    if not allow_negative and n < 0:
        return None
    return n


def parse_mileage(value: str | None) -> int | None:
    """
    Parse the ``test_mileage`` field.

    Thin wrapper around :func:`parse_int` that allows negative values —
    documented separately because the spec calls out the "< -1 miles" edge
    case as a required test query and we want the intent visible at every
    call site.
    """
    return parse_int(value, allow_negative=True)


def parse_capacity(value: str | None) -> int | None:
    """
    Parse the ``cylinder_capacity`` field.

    Zero is treated as ``None`` because some EV rows store 0 cc rather than
    leaving the field blank, and 0 is not a meaningful value for any
    downstream computation we do.
    """
    n = parse_int(value, allow_negative=False)
    if n is None or n == 0:
        return None
    return n


# ---------------------------------------------------------------------------
# Date normalization
# ---------------------------------------------------------------------------

def parse_iso_date(value: str | None) -> date | None:
    """
    Parse a date string in any of the formats the DfT MOT data is
    actually shipped in.

    Format priority (tried in order, first match wins):
        1. ``DD/MM/YYYY``  — the format the DfT CSVs use in practice.
        2. ``YYYY-MM-DD``  — the ISO format the spec promises.
        3. ``YYYYMMDD``    — occasionally seen on older files.

    Returns ``None`` for empty input or any value that does not match
    one of these layouts. A row with an unparseable date is preserved
    by the parser (other fields are still useful) and downstream code
    treats the date as "unknown".

    The function is named ``parse_iso_date`` for historical reasons —
    the original spec promised ISO-8601 but the actual data turned out
    to use DD/MM/YYYY. The name is kept stable across the codebase to
    avoid a sweeping rename; the docstring tells the truth.
    """
    if value is None:
        return None
    s = value.strip()
    if len(s) < 8:
        return None

    head = s[:10]  # enough for the two 10-char formats

    # --- format 1: DD/MM/YYYY -----------------------------------------
    if len(head) == 10 and head[2] == "/" and head[5] == "/":
        d_part, m_part, y_part = head[:2], head[3:5], head[6:10]
        if d_part.isdigit() and m_part.isdigit() and y_part.isdigit():
            try:
                return date(int(y_part), int(m_part), int(d_part))
            except ValueError:
                return None
        return None

    # --- format 2: YYYY-MM-DD -----------------------------------------
    if len(head) == 10 and head[4] == "-" and head[7] == "-":
        y_part, m_part, d_part = head[:4], head[5:7], head[8:10]
        if y_part.isdigit() and m_part.isdigit() and d_part.isdigit():
            try:
                return date(int(y_part), int(m_part), int(d_part))
            except ValueError:
                return None
        return None

    # --- format 3: YYYYMMDD -------------------------------------------
    # Use the first 8 chars; allow trailing data (e.g. time component
    # appended without a separator).
    head8 = s[:8]
    if len(head8) == 8 and head8.isdigit():
        y_part, m_part, d_part = head8[:4], head8[4:6], head8[6:8]
        try:
            return date(int(y_part), int(m_part), int(d_part))
        except ValueError:
            return None

    return None


# ---------------------------------------------------------------------------
# Query-side normalization
# ---------------------------------------------------------------------------

def normalize_make(user_input: str | None) -> str | None:
    """
    Apply the same canonical form to user-supplied make strings that the
    parser applies to source rows. ``None`` and empty inputs pass through
    as ``None`` so that ``SearchQuery.make`` stays unset.
    """
    if user_input is None:
        return None
    canon = norm_text(user_input)
    return canon if canon else None


def normalize_model(user_input: str | None) -> str | None:
    """Symmetric to :func:`normalize_make` for the model field."""
    if user_input is None:
        return None
    canon = norm_text(user_input)
    return canon if canon else None
