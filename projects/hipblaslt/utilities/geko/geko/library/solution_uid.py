# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Load source logic locations keyed by stable SolutionUID."""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import yaml

try:
    SafeLoader = yaml.CSafeLoader
except (ModuleNotFoundError, AttributeError):
    SafeLoader = yaml.SafeLoader

BASE62_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BASE62_LOOKUP = {character: index for index, character in enumerate(BASE62_ALPHABET)}
UINT64_MAX = (1 << 64) - 1


def encode_solution_uid(solution_uid: int) -> str:
    """Encode a SolutionUID in canonical unpadded ``0u`` base62 form.

    Args:
        solution_uid: Unsigned 64-bit SolutionUID.

    Returns:
        Canonical textual representation.

    Raises:
        ValueError: If ``solution_uid`` is outside the unsigned 64-bit range.
    """
    if solution_uid < 0 or solution_uid > UINT64_MAX:
        raise ValueError(f"SolutionUID is out of range for uint64: {solution_uid}")
    if solution_uid == 0:
        return "0u0"

    digits = []
    value = solution_uid
    while value:
        value, remainder = divmod(value, len(BASE62_ALPHABET))
        digits.append(BASE62_ALPHABET[remainder])
    return "0u" + "".join(reversed(digits))


def decode_solution_uid(encoded_uid: str) -> int:
    """Decode a canonical ``0u`` or ``0U`` base62 SolutionUID.

    Args:
        encoded_uid: Canonical prefixed, unpadded base62 representation.

    Returns:
        Unsigned 64-bit SolutionUID.

    Raises:
        TypeError: If ``encoded_uid`` is not a string.
        ValueError: If the representation is malformed, non-canonical, or
            outside the unsigned 64-bit range.
    """
    if not isinstance(encoded_uid, str):
        raise TypeError("SolutionUID representation must be a string")
    if len(encoded_uid) < 3 or encoded_uid[:2] not in {"0u", "0U"}:
        raise ValueError("SolutionUID must start with 0u or 0U")

    payload = encoded_uid[2:]
    if len(payload) > 1 and payload[0] == "0":
        raise ValueError("SolutionUID base62 payload must not contain leading zeros")

    value = 0
    for character in payload:
        digit = BASE62_LOOKUP.get(character)
        if digit is None:
            raise ValueError(f"Invalid SolutionUID base62 character: {character!r}")
        if value > (UINT64_MAX - digit) // len(BASE62_ALPHABET):
            raise ValueError("SolutionUID is out of range for uint64")
        value = value * len(BASE62_ALPHABET) + digit
    return value


def decode_solution_uid_column(values: Iterable[object], source: str) -> list[int]:
    """Decode a ``solutionUid`` column of SolutionUID text.

    Args:
        values: Column values, each canonical ``0u`` base62 text.
        source: What the column came from, for the error message.

    Returns:
        The decoded SolutionUIDs, in order.

    Raises:
        ValueError: If a value is not SolutionUID text, as in data written
            before Geko recorded SolutionUIDs.
    """
    uids = []
    for value in values:
        try:
            uids.append(decode_solution_uid(value))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{source}: solutionUid {value!r} is not a SolutionUID ({error}); data "
                "written before Geko recorded SolutionUIDs must be benchmarked again"
            ) from error
    return uids


def require_solution_uid_column(df: pd.DataFrame, column: str, source: str) -> None:
    """Fail by name when saved results lack a SolutionUID column.

    Results that Geko wrote before it recorded SolutionUIDs name the column
    ``solutionIdx`` (or ``solutionIdx_reference`` and ``solutionIdx_tuned``)
    and hold solution indices, which name another solution in another build.

    Args:
        df: The results to check.
        column: The SolutionUID column the caller reads, such as ``solutionUid``.
        source: What the results came from, for the message.

    Returns:
        None.

    Raises:
        ValueError: If ``df`` has no ``column``.
    """
    if column in df.columns:
        return
    legacy = column.replace("solutionUid", "solutionIdx")
    if legacy in df.columns:
        raise ValueError(
            f"{source}: has {legacy!r}, which holds solution indices, not {column!r}; data "
            "written before Geko recorded SolutionUIDs must be benchmarked again"
        )
    raise ValueError(f"{source}: missing the {column!r} column")


def load_solution_uid_index(
    match_table_path: str | Path,
) -> dict[int, tuple[str, int]]:
    """Load a UID-to-source index from ``MatchTable.yaml``.

    Args:
        match_table_path: Path to the generated UID-keyed MatchTable.

    Returns:
        Mapping from SolutionUID to ``(YAML path, local SolutionIndex)``.

    Raises:
        FileNotFoundError: If ``match_table_path`` does not exist.
        ValueError: If the MatchTable does not contain a mapping, or a key is not
            a SolutionUID, as in a MatchTable keyed by solution index.
    """
    path = Path(match_table_path)
    if not path.is_file():
        raise FileNotFoundError(f"MatchTable not found: {path}")

    with path.open(encoding="utf-8") as stream:
        data = yaml.load(stream, Loader=SafeLoader)
    if not isinstance(data, dict):
        raise ValueError(f"MatchTable must contain a mapping: {path}")

    index = {}
    for uid, location in data.items():
        try:
            index[decode_solution_uid(uid)] = (str(location[0]), int(location[1]))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"MatchTable key {uid!r} is not a SolutionUID ({error}); regenerate "
                f"{path} with a TensileCreateLibrary that keys it by SolutionUID"
            ) from error
    return index
