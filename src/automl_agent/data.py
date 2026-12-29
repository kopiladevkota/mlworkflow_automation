"""Reading tables. Large files are streamed and reservoir-sampled, never loaded whole."""

from __future__ import annotations

import io
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .util import SEED, AgentError

DELIMITERS = [",", ";", "\t", "|"]


@dataclass
class LoadReport:
    name: str
    bytes: int
    rows_total: int
    rows_used: int
    columns: int
    delimiter: str | None
    sampled: bool

    def to_dict(self) -> dict:
        return asdict(self)


def sniff(sample: bytes) -> tuple[str, str]:
    """Return (encoding, delimiter) by checking which delimiter splits lines consistently."""
    encoding = "utf-8-sig"
    try:
        # The sample may cut a multi-byte character in half, so ignore the last few bytes.
        text = sample[: max(1, len(sample) - 4)].decode(encoding) if len(sample) > 4 else sample.decode(encoding)
    except UnicodeDecodeError:
        encoding = "latin-1"
        text = sample.decode(encoding)
    # Delimiters inside quotes do not count.
    text = re.sub(r'"[^"]*"', "", text)
    lines = [line for line in text.splitlines()[:30] if line.strip()]
    if len(lines) > 2:
        lines = lines[:-1]
    if not lines:
        raise AgentError("The file is empty.")
    best, best_score = ",", -1.0
    for delimiter in DELIMITERS:
        counts = np.array([line.count(delimiter) for line in lines])
        if counts[0] == 0:
            continue
        score = float((counts == counts[0]).mean()) * 100 + min(counts[0], 50)
        if score > best_score:
            best, best_score = delimiter, score
    return encoding, best


def read_table(
    source: str | Path | bytes,
    name: str = "data.csv",
    max_rows: int = 200_000,
    chunk_rows: int = 50_000,
    min_rows: int = 20,
) -> tuple[pd.DataFrame, LoadReport]:
    """Read CSV, TSV or Excel.

    CSV files are read in chunks. Every row gets a uniform random key and the
    `max_rows` smallest keys are kept, which is a uniform sample without
    replacement in one pass. Memory stays bounded however large the file is.
    """
    is_bytes = isinstance(source, (bytes, bytearray, memoryview))
    size = len(source) if is_bytes else Path(source).stat().st_size
    if size == 0:
        raise AgentError("The file is empty.")

    def handle():
        return io.BytesIO(source) if is_bytes else open(source, "rb")

    suffix = Path(name).suffix.lower()
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        try:
            frame = pd.read_excel(handle())
        except ImportError as error:
            raise AgentError("Excel files need the openpyxl package. Save the sheet as CSV instead.") from error
        total, delimiter = len(frame), None
        if total > max_rows:
            frame = frame.sample(max_rows, random_state=SEED).sort_index()
    else:
        with handle() as stream:
            encoding, delimiter = sniff(stream.read(65_536))
        rng = np.random.default_rng(SEED)
        kept: pd.DataFrame | None = None
        keys = np.empty(0)
        total = 0
        try:
            with handle() as stream:
                reader = pd.read_csv(
                    stream,
                    sep=delimiter,
                    encoding=encoding,
                    chunksize=chunk_rows,
                    low_memory=False,
                    on_bad_lines="skip",
                )
                for chunk in reader:
                    total += len(chunk)
                    chunk_keys = rng.random(len(chunk))
                    if len(keys) >= max_rows:
                        mask = chunk_keys < keys.max()
                        chunk, chunk_keys = chunk[mask], chunk_keys[mask]
                    kept = chunk if kept is None else pd.concat([kept, chunk])
                    keys = np.concatenate([keys, chunk_keys])
                    if len(keys) > max_rows:
                        order = np.sort(np.argpartition(keys, max_rows)[:max_rows])
                        kept, keys = kept.iloc[order], keys[order]
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
            raise AgentError(f"This file could not be read as a table: {error}") from error
        frame = kept if kept is not None else pd.DataFrame()

    frame = frame.reset_index(drop=True)
    frame.columns = _unique_names([str(c).strip() for c in frame.columns])
    # A column written by DataFrame.to_csv() without index=False carries no information.
    junk = [
        c
        for c in frame.columns
        if c.startswith("Unnamed:")
        and (frame[c].isna().all() or (frame[c].is_unique and pd.api.types.is_integer_dtype(frame[c])))
    ]
    frame = frame.drop(columns=junk)
    if frame.shape[1] < 2 and min_rows > 1:
        raise AgentError("The table needs at least two columns.")
    if len(frame) < min_rows:
        raise AgentError(f"The table has {len(frame)} rows. At least {min_rows} are needed to train and test a model.")
    report = LoadReport(
        name=name,
        bytes=size,
        rows_total=total,
        rows_used=len(frame),
        columns=frame.shape[1],
        delimiter=delimiter,
        sampled=total > len(frame),
    )
    return frame, report


def _unique_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    result = []
    for name in names:
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        seen.setdefault(name, 0)
        result.append(name)
    return result
