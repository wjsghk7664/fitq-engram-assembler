#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FITQ 1.0 & 2.0 Engram / Lookup-Table Assembler & Cryptographic Verifier (Zero-Dependency, Pure Python).

Supports BOTH container formats automatically:
  - **FITQ 2.0** (``fitq_manifest.json`` + sharded ``.safetensors`` + ``model.safetensors.index.json``):
    Zero-copy assembly in <1 second via ``--link-mode auto|symlink|hardlink|copy``, re-indexing
    ``model.safetensors.index.json`` (``weight_map``, ``metadata.total_size``), merging canonical
    ``fitq_manifest.json`` (``meta.shards``, ``tensors``, layout-invariant float-free ``weights_sha256``,
    ``meta.signature``), updating ``config.json`` ``quantization_config``, and verifying strict
    256 B / 16 KiB zero-copy alignment and per-shard / per-tensor SHA-256 digests.
  - **FITQ 1.0** (monolithic ``model.fitq`` binary container):
    100% backward-compatible streaming assembly, inspection, and verification at SSD/NVMe speed.

Zero external dependencies: Python 3.9+ standard library only (no PyTorch, no NumPy, no safetensors, no GPU).
"""
from __future__ import annotations

import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import time
from typing import Any

# ---- Shared constants ----
FORMAT_MAGIC = b"FITQ"
FORMAT_NAME = "FITQ"
SIG_PATTERN = b'"signature":"'
COPY_CHUNK = 8 * 1024 * 1024  # 8 MiB streaming buffer
_ZERO_1M = b"\x00" * (1 << 20)
TABLE_ROLES = frozenset({"table", "table_const"})

# ---- FITQ 1.0 constants ----
FORMAT_VERSION = 1
PREFIX_BYTES = 16
ALIGN = 64
ZERO_PAD = b"\x00" * ALIGN

# ---- FITQ 2.0 constants (FORMAT.md v2) ----
FORMAT_VERSION_20 = 2
MANIFEST_NAME = "fitq_manifest.json"
SAFETENSORS_EXT = ".safetensors"
SAFETENSORS_SINGLE_NAME = "model.safetensors"
SAFETENSORS_INDEX_NAME = "model.safetensors.index.json"
TILE_ORDER_V2 = "input_major"
ALIGN_V2 = 256
SHARD_ALIGN_V2 = 16384
PAD_TENSOR_PREFIX = "__fitq_pad_"
SHARD_PAD_TENSOR = "__fitq_shard_pad"
QUANT_METHOD = "fitq"
VALID_SNAPSHOTS_V2 = frozenset({"2.0", "2.0-dev"})
KNOWN_REQUIRED_FEATURES_V2: frozenset[str] = frozenset()
ALIGNED_PART_SUFFIXES_V2 = (".streams", ".q", ".s_row", ".scales")
LEGACY_V1_CODES = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})
RETIRED_KINDS_V2 = frozenset({"plain6", "int6row", "packed4row", "nvfp4", "mxfp8"})
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_PLAIN_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
_SHARD_STEM_RE = re.compile(r"^(.+?)-\d{5}-of-\d{5}\.safetensors$")

DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "U16": 2, "I16": 2,
    "U32": 4, "I32": 4, "U64": 8, "I64": 8, "F16": 2,
    "BF16": 2, "F32": 4, "F64": 8, "F8_E4M3": 1, "F8_E5M2": 1,
}

# FORMAT.md §2 unified 15-code fq ladder: code -> (V, L, kS_c, f_bits, W)
CODE_SPECS_V2: dict[str, tuple[int, int, int, int, int]] = {
    "fq0p5":  (16, 32,  8, 0,  4),
    "fq0p75": (16, 32, 12, 0,  6),
    "fq1":    ( 8, 32,  8, 0,  8),
    "fq1p25": ( 8, 32, 10, 0, 10),
    "fq1p5":  ( 8, 32, 12, 0, 12),
    "fq1p75": ( 4, 32,  7, 0, 14),
    "fq2":    ( 4, 32,  8, 0, 16),
    "fq2p5":  ( 4, 32, 10, 0, 20),
    "fq3":    ( 4, 32,  8, 1, 24),
    "fq3p5":  ( 4, 24,  6, 2, 28),
    "fq4":    ( 4, 32,  8, 2, 32),
    "fq4p5":  ( 4, 32, 10, 2, 36),
    "fq5":    ( 4, 32,  8, 3, 40),
    "fq5p5":  ( 4, 24,  6, 4, 44),
    "fq6":    ( 4, 32,  8, 4, 48),
}

COMMON_KEYS_V2 = frozenset({"kind", "layer", "parts", "role", "shape", "shard"})
KIND_KEYS_V2: dict[str, frozenset[str]] = {
    "packed": frozenset({"code", "effort", "rot_in", "rot_out", "sign_in", "tile_order", "unit"}),
    "plain8": frozenset({"rot_in", "rot_out", "sign_in"}),
    "int8row": frozenset(),
    "packedrow": frozenset({"code", "effort", "unit"}),
    "exact": frozenset({"dtype"}),
    "signs": frozenset({"block", "n"}),
}


class FitqFormatError(ValueError):
    """Raised when an input or output file violates the FITQ 1.0 or FITQ 2.0 specification."""


# =============================================================================
# Common formatting, JSON, and low-level helpers
# =============================================================================

def _align64(n: int) -> int:
    return (n + ALIGN - 1) & ~(ALIGN - 1)


def _padded_header_len(text_len: int) -> int:
    return _align64(PREFIX_BYTES + text_len) - PREFIX_BYTES


def _is_int(x: Any) -> bool:
    return type(x) is int


def _is_pow2(x: Any) -> bool:
    return _is_int(x) and x >= 1 and (x & (x - 1)) == 0


def canonical_json(obj: Any) -> str:
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except ValueError as exc:
        raise FitqFormatError(f"cannot serialize canonical JSON (NaN/Infinity disallowed): {exc}") from None


def _fmt_bytes(n: int) -> str:
    if n >= 10**9:
        return f"{n / 1e9:.2f} GB"
    if n >= 10**6:
        return f"{n / 1e6:.1f} MB"
    if n >= 10**3:
        return f"{n / 1e3:.1f} KB"
    return f"{n} B"


def _fmt_eta(sec: float) -> str:
    if sec < 0 or sec > 86400 * 7:
        return "--"
    if sec < 1.0:
        return f"{sec * 1000.0:.0f}ms"
    s = int(round(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise FitqFormatError(f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_json_constant(name: str) -> Any:
    raise FitqFormatError(f"non-standard JSON constant disallowed: {name!r}")


def _skip_ws(t: bytes, i: int) -> int:
    while i < len(t) and t[i] in b" \t\n\r":
        i += 1
    return i


def _value_end(t: bytes, i: int) -> int:
    c = t[i : i + 1]
    if c == b'"':
        j = i + 1
        while j < len(t):
            ch = t[j : j + 1]
            if ch == b"\\":
                j += 2
            elif ch == b'"':
                return j + 1
            else:
                j += 1
        raise FitqFormatError("header: unterminated JSON string")
    if c in (b"{", b"["):
        depth, j = 0, i
        while j < len(t):
            ch = t[j : j + 1]
            if ch == b'"':
                j = _value_end(t, j)
                continue
            if ch in (b"{", b"["):
                depth += 1
            elif ch in (b"}", b"]"):
                depth -= 1
                if depth == 0:
                    return j + 1
            j += 1
        raise FitqFormatError("header: unterminated JSON container")
    j = i
    while j < len(t) and t[j : j + 1] not in b",}] \t\n\r":
        j += 1
    return j


def _object_member_spans(t: bytes, i: int) -> dict[str, tuple[int, int]]:
    i = _skip_ws(t, i)
    if t[i : i + 1] != b"{":
        raise FitqFormatError("header: expected JSON object")
    i = _skip_ws(t, i + 1)
    out: dict[str, tuple[int, int]] = {}
    if t[i : i + 1] == b"}":
        return out
    while True:
        i = _skip_ws(t, i)
        if t[i : i + 1] != b'"':
            raise FitqFormatError("header: expected string key")
        ke = _value_end(t, i)
        key = json.loads(t[i:ke].decode("utf-8"))
        i = _skip_ws(t, ke)
        if t[i : i + 1] != b":":
            raise FitqFormatError("header: expected ':'")
        vs = _skip_ws(t, i + 1)
        ve = _value_end(t, vs)
        out[key] = (vs, ve)
        i = _skip_ws(t, ve)
        if t[i : i + 1] == b",":
            i += 1
            continue
        if t[i : i + 1] == b"}":
            return out
        raise FitqFormatError("header: expected ',' or '}'")


def _object_members(t: bytes, i: int) -> dict[str, bytes]:
    return {k: t[a:b] for k, (a, b) in _object_member_spans(t, i).items()}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(COPY_CHUNK)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _is_all_zero(buf: bytes) -> bool:
    n = len(buf)
    pos = 0
    while pos < n:
        end = min(pos + len(_ZERO_1M), n)
        if buf[pos:end] != _ZERO_1M[: end - pos]:
            return False
        pos = end
    return True


def _check_little_endian() -> None:
    if sys.byteorder != "little":
        raise FitqFormatError("FITQ tools require a little-endian host")


# =============================================================================
# Auto-detection (FITQ 1.0 vs FITQ 2.0)
# =============================================================================

def _requested_shard_name(path: Path) -> str | None:
    raw_p = path.expanduser()
    if raw_p.suffix.lower() == SAFETENSORS_EXT:
        return raw_p.name
    return None


def detect_fitq_target(path: Path) -> tuple[int, Path, Path | None]:
    """Auto-detect FITQ container version.

    Returns ``(version, target_file, folder_or_none)``:
      - ``(1, fitq_file, folder_or_none)`` for FITQ 1.0 (``.fitq`` binary container)
      - ``(2, manifest_json, folder)`` for FITQ 2.0 (``fitq_manifest.json`` + ``.safetensors``)
    """
    raw_p = path.expanduser()
    # Keep symlinked filenames anchored in their own parent directory before dereferencing.
    if raw_p.name and raw_p.suffix.lower() == SAFETENSORS_EXT:
        parent = raw_p.parent.resolve()
        abs_p = parent / raw_p.name
        if not abs_p.is_file():
            raise FitqFormatError(f"{abs_p}: file or directory not found")
        man = parent / MANIFEST_NAME
        if not man.is_file():
            raise FitqFormatError(f"{abs_p}: sibling {MANIFEST_NAME} not found in {parent}")
        return FORMAT_VERSION_20, man, parent
    if raw_p.name and (raw_p.name == MANIFEST_NAME or raw_p.suffix.lower() == ".json"):
        parent = raw_p.parent.resolve()
        abs_p = parent / raw_p.name
        if not abs_p.is_file():
            raise FitqFormatError(f"{abs_p}: file or directory not found")
        return FORMAT_VERSION_20, abs_p, parent

    p = raw_p.resolve()
    if p.is_dir():
        manifest = p / MANIFEST_NAME
        fitqs = sorted(c for c in p.glob("*.fitq") if c.is_file())
        if manifest.is_file() and fitqs:
            raise FitqFormatError(
                f"{p}: ambiguous FITQ folder containing both {MANIFEST_NAME} (v2) and {[c.name for c in fitqs]} (v1)"
            )
        if manifest.is_file():
            return FORMAT_VERSION_20, manifest, p
        cand = p / "model.fitq"
        if cand.is_file():
            return FORMAT_VERSION, cand, p
        if len(fitqs) == 1:
            return FORMAT_VERSION, fitqs[0], p
        raise FitqFormatError(
            f"{p}: expected FITQ 2.0 '{MANIFEST_NAME}' or FITQ 1.0 'model.fitq' / single '*.fitq' "
            f"(found {len(fitqs)} .fitq file(s))"
        )
    if not p.is_file():
        raise FitqFormatError(f"{p}: file or directory not found")
    if p.name == MANIFEST_NAME or p.suffix.lower() == ".json":
        return FORMAT_VERSION_20, p, p.parent
    if p.suffix.lower() == ".fitq":
        return FORMAT_VERSION, p, None
    # Sniff magic bytes as fallback
    with open(p, "rb") as f:
        head = f.read(4)
    if head == FORMAT_MAGIC:
        return FORMAT_VERSION, p, None
    if head.lstrip().startswith(b"{"):
        return FORMAT_VERSION_20, p, p.parent
    raise FitqFormatError(f"{p}: unrecognized FITQ input (expected .fitq, {MANIFEST_NAME}, or model folder)")


def resolve_fitq_file(path: Path) -> tuple[Path, Path | None]:
    """Backward-compatible FITQ 1.0 resolver returning ``(fitq_file, folder_or_none)``."""
    p = path.expanduser().resolve()
    if p.is_dir():
        cand = p / "model.fitq"
        if cand.is_file():
            return cand, p
        fitqs = sorted(p.glob("*.fitq"))
        if len(fitqs) == 1:
            return fitqs[0], p
        raise FitqFormatError(
            f"{p}: expected 'model.fitq' or a single '*.fitq' file in directory (found {len(fitqs)})"
        )
    if not p.is_file():
        raise FitqFormatError(f"{p}: file not found")
    return p, None


# =============================================================================
# FITQ 1.0 implementation (100% preserved for backward compatibility)
# =============================================================================

def stored_signature10(raw_text: bytes) -> tuple[str, str]:
    """Compute FITQ 1.0 stored vs expected signature directly from unpadded stored header bytes."""
    if raw_text.count(SIG_PATTERN) != 1:
        raise FitqFormatError(
            f"1.0 header must contain {SIG_PATTERN!r} exactly once (found {raw_text.count(SIG_PATTERN)})"
        )
    idx = raw_text.index(SIG_PATTERN) + len(SIG_PATTERN)
    stored = raw_text[idx : idx + 64].decode("ascii")
    if len(stored) != 64 or raw_text[idx + 64 : idx + 65] != b'"':
        raise FitqFormatError("malformed 64-hex meta.signature")
    zeroed = raw_text[:idx] + (b"0" * 64) + raw_text[idx + 64 :]
    computed = hashlib.sha256(zeroed).hexdigest()
    return stored, computed


def stored_weights_sha256(raw_text: bytes) -> str:
    """Compute FITQ 1.0 weights_sha256 directly from stored header bytes (SPEC §4.2.1)."""
    top = _object_members(raw_text, 0)
    meta_bytes = top["meta"]
    tensors_bytes = top["tensors"]
    meta_m = _object_members(meta_bytes, 0)
    tsha_bytes = meta_m["tensor_sha256"]
    payload = b'{"tensor_sha256":' + tsha_bytes + b',"tensors":' + tensors_bytes + b"}"
    return hashlib.sha256(payload).hexdigest()


def read_fitq_header(path: Path) -> tuple[int, dict[str, Any], bytes, int]:
    """Read and validate a FITQ 1.0 header. Returns ``(H, hdr_dict, raw_unpadded_text, file_size)``."""
    file_size = path.stat().st_size
    if file_size < PREFIX_BYTES:
        raise FitqFormatError(f"{path}: file too small ({file_size} B)")
    with open(path, "rb") as f:
        prefix = f.read(PREFIX_BYTES)
        magic = prefix[:4]
        if magic != FORMAT_MAGIC:
            raise FitqFormatError(f"{path}: invalid magic {magic!r} (expected {FORMAT_MAGIC!r})")
        ver, H = struct.unpack("<IQ", prefix[4:16])
        if ver != FORMAT_VERSION:
            raise FitqFormatError(f"{path}: unsupported container version {ver} (expected {FORMAT_VERSION})")
        if (PREFIX_BYTES + H) % ALIGN != 0 or PREFIX_BYTES + H > file_size:
            raise FitqFormatError(f"{path}: invalid header length H={H} for file size {file_size}")
        padded = f.read(H)
    raw_text = padded.rstrip(b" ")
    pad_len = len(padded) - len(raw_text)
    if pad_len >= ALIGN:
        raise FitqFormatError(f"{path}: non-minimal header padding ({pad_len} spaces)")
    hdr = json.loads(
        raw_text.decode("utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_json_constant,
    )
    if hdr.get("format") != "FITQ" or hdr.get("version") != 1:
        raise FitqFormatError(f"{path}: invalid top-level format/version")
    meta = hdr.get("meta")
    tensors = hdr.get("tensors")
    if not isinstance(meta, dict) or not isinstance(tensors, dict):
        raise FitqFormatError(f"{path}: missing meta or tensors")
    if meta.get("snapshot") != "1.0":
        raise FitqFormatError(f"{path}: non-1.0 FITQ snapshot {meta.get('snapshot')!r} (expected '1.0')")
    if "sizes" in meta or "stats" in meta:
        raise FitqFormatError(f"{path}: forbidden legacy key ('sizes'/'stats') in FITQ 1.0 header")

    stored_sig, comp_sig = stored_signature10(raw_text)
    if stored_sig != comp_sig:
        raise FitqFormatError(f"{path}: header signature mismatch ({stored_sig[:16]} != {comp_sig[:16]})")
    comp_wsha = stored_weights_sha256(raw_text)
    if meta.get("weights_sha256") != comp_wsha:
        raise FitqFormatError(
            f"{path}: weights_sha256 mismatch ({str(meta.get('weights_sha256'))[:16]} != {comp_wsha[:16]})"
        )

    pos = 0
    for tname in sorted(tensors):
        parts = tensors[tname].get("parts")
        if not isinstance(parts, dict) or not parts:
            raise FitqFormatError(f"{path}: tensor {tname!r} has missing/empty parts")
        for pname in sorted(parts):
            off, nb = parts[pname]
            want_off = _align64(pos)
            if off != want_off or nb <= 0:
                raise FitqFormatError(
                    f"{path}: tensor {tname!r}.{pname} invalid offset/size [{off}, {nb}] (expected off={want_off})"
                )
            pos = off + nb
    expected_total = PREFIX_BYTES + H + pos
    if file_size != expected_total:
        raise FitqFormatError(f"{path}: file size {file_size} != header expected {expected_total}")
    return H, hdr, raw_text, file_size


def build_header10(
    entries: dict[str, dict[str, Any]],
    part_sizes: dict[str, dict[str, int]],
    tensor_hashes: dict[str, str],
    meta_in: dict[str, Any],
) -> tuple[bytes, int, int, dict[str, dict[str, int]]]:
    """Lay out tensors in FITQ 1.0 canonical order and sign header per SPEC §4.2.1."""
    tensors: dict[str, dict[str, Any]] = {}
    offsets: dict[str, dict[str, int]] = {}
    end = 0
    for name in sorted(entries):
        e = dict(entries[name])
        e["parts"] = {}
        offsets[name] = {}
        for pname in sorted(part_sizes[name]):
            nb = int(part_sizes[name][pname])
            if nb <= 0:
                raise FitqFormatError(f"tensor {name!r}.{pname}: non-positive byte count {nb}")
            off = _align64(end)
            e["parts"][pname] = [off, nb]
            offsets[name][pname] = off
            end = off + nb
        tensors[name] = e

    meta = dict(meta_in)
    for k in ("sizes", "stats", "weights_sha256", "signature"):
        meta.pop(k, None)
    meta["snapshot"] = "1.0"
    meta["tensor_sha256"] = {n: tensor_hashes[n] for n in sorted(tensor_hashes)}
    meta["weights_sha256"] = hashlib.sha256(
        canonical_json({"tensor_sha256": meta["tensor_sha256"], "tensors": tensors}).encode("ascii")
    ).hexdigest()
    meta["signature"] = "0" * 64
    text = canonical_json(
        {"format": "FITQ", "version": FORMAT_VERSION, "meta": meta, "tensors": tensors}
    ).encode("ascii")
    if text.count(SIG_PATTERN) != 1:
        raise FitqFormatError(f"1.0 header: {SIG_PATTERN!r} occurred {text.count(SIG_PATTERN)} times")
    idx = text.index(SIG_PATTERN) + len(SIG_PATTERN)
    sig = hashlib.sha256(text).hexdigest().encode("ascii")
    signed_text = text[:idx] + sig + text[idx + 64 :]
    H = _padded_header_len(len(signed_text))
    total_size = PREFIX_BYTES + H + end
    return signed_text, H, total_size, offsets


def _inspect_v1(fitq_path: Path) -> int:
    H, hdr, _, file_size = read_fitq_header(fitq_path)
    meta = hdr["meta"]
    tensors = hdr["tensors"]
    by_kind: dict[str, int] = {}
    by_role_bytes: dict[str, int] = {}
    table_tensors: list[tuple[str, str, Any, int]] = []
    for name, e in sorted(tensors.items()):
        kind = str(e.get("kind"))
        role = str(e.get("role", "other"))
        nbytes = sum(int(v[1]) for v in e["parts"].values())
        by_kind[kind] = by_kind.get(kind, 0) + 1
        by_role_bytes[role] = by_role_bytes.get(role, 0) + nbytes
        if role in TABLE_ROLES:
            table_tensors.append((name, kind, e.get("code"), nbytes))

    print(f"File         : {fitq_path}")
    print(f"Size         : {_fmt_bytes(file_size)} ({file_size:,} B)")
    print(f"Format       : FITQ v{hdr['version']} (snapshot {meta.get('snapshot')}, header {H:,} B)")
    print(f"Source model : {meta.get('source_model', '(unspecified)')}")
    print(f"Partial      : {meta.get('partial')}")
    print(f"Tensors      : {len(tensors):,}  kinds={by_kind}")
    print(f"weights_sha  : {meta['weights_sha256']}")
    print(f"signature    : {meta['signature']} (VALID)")
    print("Role bytes   :")
    for r, b in sorted(by_role_bytes.items(), key=lambda kv: -kv[1]):
        print(f"  - {r:<14s} {_fmt_bytes(b):>10s}")
    if table_tensors:
        print(f"Engram/Table : EMBEDDED ({len(table_tensors)} tensor(s))")
        for name, kind, code, nb in table_tensors:
            cinfo = f" code={code}" if code else ""
            print(f"  - {name}: {kind}{cinfo} ({_fmt_bytes(nb)})")
    else:
        print("Engram/Table : OMITTED (ready to assemble with an Engram .fitq pack)")
    return 0


def _verify_v1(fitq_path: Path, folder: Path | None, fast: bool) -> int:
    t0 = time.monotonic()
    H, hdr, _, file_size = read_fitq_header(fitq_path)
    meta = hdr["meta"]
    tensors = hdr["tensors"]
    tsha_map = meta.get("tensor_sha256") or {}
    print(f"[verify] FITQ 1.0 header + signature + weights_sha256 OK ({len(tensors):,} tensors, {_fmt_bytes(file_size)})")

    if not fast:
        data_base = PREFIX_BYTES + H
        total_payload = file_size - data_base
        done = 0
        last_print = t0
        file_h = hashlib.sha256()
        with open(fitq_path, "rb") as f:
            header_bytes = f.read(data_base)
            file_h.update(header_bytes)
            pos = 0
            for tname in sorted(tensors):
                th = hashlib.sha256()
                parts = tensors[tname]["parts"]
                for pname in sorted(parts):
                    off, nb = parts[pname]
                    if off > pos:
                        gap = f.read(off - pos)
                        if not _is_all_zero(gap):
                            raise FitqFormatError(f"{fitq_path}: non-zero gap before {tname}.{pname}")
                        file_h.update(gap)
                        pos = off
                    rem = nb
                    while rem > 0:
                        chunk = f.read(min(COPY_CHUNK, rem))
                        if not chunk:
                            raise FitqFormatError(f"{fitq_path}: unexpected EOF in {tname}.{pname}")
                        th.update(chunk)
                        file_h.update(chunk)
                        rem -= len(chunk)
                        done += len(chunk)
                    pos += nb
                want_sha = tsha_map.get(tname)
                got_sha = th.hexdigest()
                if want_sha != got_sha:
                    raise FitqFormatError(
                        f"{fitq_path}: tensor {tname!r} SHA-256 mismatch ({got_sha[:16]} != {str(want_sha)[:16]})"
                    )
                now = time.monotonic()
                if now - last_print >= 1.0:
                    dt = max(now - t0, 1e-6)
                    rate = done / dt
                    pct = 100.0 * done / max(total_payload, 1)
                    eta = (total_payload - done) / max(rate, 1.0)
                    print(
                        f"\r[verify] {pct:5.1f}%  {_fmt_bytes(done)} / {_fmt_bytes(total_payload)}  "
                        f"{rate / 1e6:6.1f} MB/s  ETA {_fmt_eta(eta)}   ",
                        end="",
                        flush=True,
                    )
                    last_print = now
        print(f"\r[verify] 100.0%  {_fmt_bytes(total_payload)} verified in {_fmt_eta(time.monotonic() - t0)}               ")
        got_file_sha = file_h.hexdigest()
        sidecar = fitq_path.parent / f"{fitq_path.name}.sha256"
        if sidecar.is_file():
            want_file_sha = sidecar.read_text(encoding="utf-8").strip().splitlines()[0].split()[0].lower()
            if want_file_sha != got_file_sha:
                raise FitqFormatError(f"{sidecar}: file SHA-256 mismatch ({got_file_sha[:16]} != {want_file_sha[:16]})")
            print(f"[verify] Sidecar {sidecar.name} OK ({got_file_sha[:16]}...)")

    if folder is not None and isinstance(meta.get("source_files"), dict):
        for fname, info in sorted(meta["source_files"].items()):
            sf = folder / fname
            if not sf.is_file():
                raise FitqFormatError(f"missing source_file {fname!r} in {folder}")
            if sf.stat().st_size != int(info["bytes"]):
                raise FitqFormatError(f"source_file {fname!r} size mismatch")
            if not fast and _file_sha256(sf) != str(info["sha256"]):
                raise FitqFormatError(f"source_file {fname!r} sha256 mismatch")
        print(f"[verify] Folder source_files ({len(meta['source_files'])}) OK")

    print("[verify] PASS")
    return 0


def _assemble_v1(
    base_fitq: Path,
    base_folder: Path | None,
    engram_fitq: Path,
    args: argparse.Namespace,
) -> int:
    out_arg = Path(args.out).expanduser().resolve()
    if out_arg.suffix.lower() == ".fitq":
        out_fitq = out_arg
        out_folder = out_arg.parent
        copy_sidecars = False
    else:
        out_folder = out_arg
        out_fitq = out_folder / "model.fitq"
        copy_sidecars = base_folder is not None

    if out_folder.exists():
        if not out_folder.is_dir():
            raise FitqFormatError(f"{out_folder} exists and is not a directory")
        if (out_folder / MANIFEST_NAME).exists():
            raise FitqFormatError(
                f"{out_folder} contains FITQ 2.0 {MANIFEST_NAME}; refusing to mix FITQ 1.0 and FITQ 2.0"
            )
    if out_fitq.exists() and not args.force:
        raise FitqFormatError(f"{out_fitq} already exists (pass --force to overwrite)")
    if out_fitq in (base_fitq, engram_fitq):
        raise FitqFormatError("output path must be different from --base and --engram inputs")
    v1_sidecar_items: list[Path] = []
    if copy_sidecars and base_folder is not None:
        v1_skip_low = {base_fitq.name.lower(), f"{base_fitq.name}.sha256".lower(), "sha256sums.txt"}
        for item in sorted(base_folder.iterdir()):
            low = item.name.lower()
            if (
                low in v1_skip_low
                or item.name.startswith(".")
                or low.endswith(".fitq")
                or low.endswith(".fitq.sha256")
                or not item.is_file()
            ):
                continue
            v1_sidecar_items.append(item)
    if out_folder.exists() and not args.force:
        planned_targets: list[Path] = [out_folder / f"{out_fitq.name}.sha256"]
        if copy_sidecars and base_folder is not None:
            planned_targets.append(out_folder / "SHA256SUMS.txt")
            planned_targets.extend(out_folder / it.name for it in v1_sidecar_items)
        for dst in planned_targets:
            if dst.exists() or dst.is_symlink():
                raise FitqFormatError(f"{dst} already exists (pass --force to overwrite)")

    print(f"[assemble] Reading FITQ 1.0 base   : {base_fitq}")
    base_H, base_hdr, _, _ = read_fitq_header(base_fitq)
    print(f"[assemble] Reading FITQ 1.0 engram : {engram_fitq}")
    eng_H, eng_hdr, _, _ = read_fitq_header(engram_fitq)

    base_meta = base_hdr["meta"]
    eng_meta = eng_hdr["meta"]
    if base_meta.get("partial") is not None:
        raise FitqFormatError(f"base model is partial ({base_meta.get('partial')!r}); expected a complete model")
    if eng_meta.get("partial") is not None:
        raise FitqFormatError(f"engram pack is partial ({eng_meta.get('partial')!r}); expected a complete engram pack")

    bm_src = str(base_meta.get("source_model") or "").strip()
    em_src = str(eng_meta.get("source_model") or "").strip()
    if bm_src and em_src and bm_src != em_src and not args.allow_mismatch:
        raise FitqFormatError(
            f"source_model mismatch: base={bm_src!r} vs engram={em_src!r} (pass --allow-mismatch to override)"
        )

    base_tensors = base_hdr["tensors"]
    eng_tensors = eng_hdr["tensors"]
    base_tsha = base_meta["tensor_sha256"]
    eng_tsha = eng_meta["tensor_sha256"]

    selected_eng: list[str] = [
        name for name, e in sorted(eng_tensors.items()) if str(e.get("role", "")) in TABLE_ROLES
    ]
    if not selected_eng:
        raise FitqFormatError(f"{engram_fitq}: contains no tensors with role in {sorted(TABLE_ROLES)}")

    merged_entries: dict[str, dict[str, Any]] = {}
    merged_sizes: dict[str, dict[str, int]] = {}
    merged_hashes: dict[str, str] = {}
    part_sources: dict[str, dict[str, tuple[str, int, int]]] = {}

    base_data_base = PREFIX_BYTES + base_H
    eng_data_base = PREFIX_BYTES + eng_H

    eng_set = set(selected_eng)
    for name, e in sorted(base_tensors.items()):
        if name in eng_set:
            if str(e.get("role", "")) not in TABLE_ROLES:
                raise FitqFormatError(
                    f"refusing to replace non-table base tensor {name!r} (role={e.get('role')!r})"
                )
            if not args.replace_tables:
                raise FitqFormatError(
                    f"base model already contains table tensor {name!r} (pass --replace-tables to replace it)"
                )
            continue
        entry_clean = {k: v for k, v in e.items() if k != "parts"}
        merged_entries[name] = entry_clean
        merged_sizes[name] = {pn: int(pv[1]) for pn, pv in e["parts"].items()}
        merged_hashes[name] = str(base_tsha[name])
        part_sources[name] = {
            pn: ("base", base_data_base + int(pv[0]), int(pv[1])) for pn, pv in e["parts"].items()
        }

    eng_codes: set[str] = set()
    eng_kinds: set[str] = set()
    for name in selected_eng:
        e = eng_tensors[name]
        entry_clean = {k: v for k, v in e.items() if k != "parts"}
        merged_entries[name] = entry_clean
        merged_sizes[name] = {pn: int(pv[1]) for pn, pv in e["parts"].items()}
        merged_hashes[name] = str(eng_tsha[name])
        part_sources[name] = {
            pn: ("engram", eng_data_base + int(pv[0]), int(pv[1])) for pn, pv in e["parts"].items()
        }
        eng_kinds.add(str(e.get("kind", "")))
        if e.get("code"):
            eng_codes.add(str(e["code"]))

    merged_meta = dict(base_meta)
    merged_meta["partial"] = None
    if len(eng_codes) == 1:
        merged_meta["table"] = next(iter(eng_codes))
    elif len(eng_kinds) == 1:
        merged_meta["table"] = next(iter(eng_kinds))
    if eng_meta.get("table"):
        merged_meta["table"] = eng_meta["table"]

    signed_text, out_H, out_total, out_offsets = build_header10(
        merged_entries, merged_sizes, merged_hashes, merged_meta
    )

    out_folder.mkdir(parents=True, exist_ok=True)
    free_b = shutil.disk_usage(str(out_folder)).free
    if free_b < out_total + (64 << 20):
        raise FitqFormatError(
            f"insufficient free disk space on {out_folder}: need {_fmt_bytes(out_total)}, free {_fmt_bytes(free_b)}"
        )

    print(
        f"[assemble] Plan : {len(merged_entries):,} tensors "
        f"({len(merged_entries) - len(selected_eng):,} base + {len(selected_eng)} engram) -> {_fmt_bytes(out_total)}"
    )
    print(f"[assemble] Out  : {out_fitq} (verify={'ON' if not args.no_verify else 'OFF'})")

    tmp_fitq = out_fitq.with_name(f".{out_fitq.name}.assembling.tmp")
    if tmp_fitq.exists():
        tmp_fitq.unlink()

    t0 = time.monotonic()
    last_print = t0
    written_payload = 0
    total_payload = out_total - (PREFIX_BYTES + out_H)
    file_h = hashlib.sha256()

    try:
        with (
            open(base_fitq, "rb") as f_base,
            open(engram_fitq, "rb") as f_eng,
            open(tmp_fitq, "wb") as f_out,
        ):
            prefix = FORMAT_MAGIC + struct.pack("<IQ", FORMAT_VERSION, out_H)
            padded_hdr = signed_text + (b" " * (out_H - len(signed_text)))
            f_out.write(prefix)
            f_out.write(padded_hdr)
            file_h.update(prefix)
            file_h.update(padded_hdr)

            cur_rel = 0
            srcs = {"base": f_base, "engram": f_eng}
            do_verify = not args.no_verify

            for tname in sorted(merged_entries):
                th = hashlib.sha256() if do_verify else None
                for pname in sorted(merged_sizes[tname]):
                    want_rel = out_offsets[tname][pname]
                    if want_rel > cur_rel:
                        pad = b"\x00" * (want_rel - cur_rel)
                        f_out.write(pad)
                        file_h.update(pad)
                        cur_rel = want_rel

                    src_tag, src_abs, nb = part_sources[tname][pname]
                    sf = srcs[src_tag]
                    sf.seek(src_abs)
                    rem = nb
                    while rem > 0:
                        chunk = sf.read(min(COPY_CHUNK, rem))
                        if not chunk:
                            raise FitqFormatError(f"unexpected EOF reading {src_tag}:{tname}.{pname}")
                        f_out.write(chunk)
                        file_h.update(chunk)
                        if th is not None:
                            th.update(chunk)
                        rem -= len(chunk)
                        written_payload += len(chunk)
                    cur_rel += nb

                if th is not None:
                    got = th.hexdigest()
                    want = merged_hashes[tname]
                    if got != want:
                        raise FitqFormatError(
                            f"corrupt input detected in {tname!r}: SHA-256 {got[:16]} != expected {want[:16]}"
                        )

                now = time.monotonic()
                if now - last_print >= 0.5:
                    dt = max(now - t0, 1e-6)
                    rate = written_payload / dt
                    pct = 100.0 * written_payload / max(total_payload, 1)
                    eta = (total_payload - written_payload) / max(rate, 1.0)
                    print(
                        f"\r[assemble] {pct:5.1f}%  {_fmt_bytes(written_payload)} / {_fmt_bytes(total_payload)}  "
                        f"{rate / 1e6:6.1f} MB/s  ETA {_fmt_eta(eta)}   ",
                        end="",
                        flush=True,
                    )
                    last_print = now

            if f_out.tell() != out_total:
                raise FitqFormatError(f"internal size mismatch: wrote {f_out.tell()} != expected {out_total}")
            f_out.flush()
            os.fsync(f_out.fileno())

        os.replace(tmp_fitq, out_fitq)
    except Exception:
        if tmp_fitq.exists():
            try:
                tmp_fitq.unlink()
            except OSError:
                pass
        raise

    dt = max(time.monotonic() - t0, 1e-6)
    print(
        f"\r[assemble] 100.0%  {_fmt_bytes(out_total)} written in {_fmt_eta(dt)} "
        f"({out_total / dt / 1e6:.1f} MB/s)               "
    )

    read_fitq_header(out_fitq)

    file_sha = file_h.hexdigest()
    sha_sidecar = out_fitq.parent / f"{out_fitq.name}.sha256"
    sha_sidecar.write_text(f"{file_sha}  {out_fitq.name}\n", encoding="utf-8")

    if copy_sidecars and base_folder is not None:
        copied = 0
        for item in v1_sidecar_items:
            dst = out_folder / item.name
            shutil.copy2(item, dst)
            copied += 1
        sums_lines = [f"{file_sha}  {out_fitq.name}"]
        for item in sorted(out_folder.iterdir()):
            if (
                item.name in (out_fitq.name, sha_sidecar.name)
                or item.name.lower() == "sha256sums.txt"
                or item.name.startswith(".")
            ):
                continue
            if item.is_file():
                sums_lines.append(f"{_file_sha256(item)}  {item.name}")
        (out_folder / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
        print(f"[assemble] Copied {copied} model sidecar file(s) & wrote SHA256SUMS.txt")

    print(f"[assemble] DONE! {out_fitq.name} sha256={file_sha}")
    return 0


# =============================================================================
# FITQ 2.0 specification helpers (pure Python stdlib, 100% FORMAT.md v2)
# =============================================================================

def is_pad_tensor_name_v2(st_name: str) -> bool:
    return st_name == SHARD_PAD_TENSOR or st_name.startswith(PAD_TENSOR_PREFIX)


def _needs_align_256(st_name: str, nbytes: int, force_align_256: bool = False) -> bool:
    return bool(force_align_256) or nbytes >= ALIGN_V2 or st_name.endswith(ALIGNED_PART_SUFFIXES_V2)


def ring_word_counts_v2(ns: int, kS_c: int, f_bits: int) -> tuple[int, int]:
    wc = -(-(ns * kS_c) // 32)
    if f_bits == 0:
        return wc, 0
    if f_bits == 1:
        return wc, (ns + 7) // 8
    if f_bits == 2:
        return wc, ns // 4
    if f_bits == 3:
        return wc, (3 * ns + 7) // 8
    if f_bits == 4:
        return wc, ns // 2
    raise FitqFormatError(f"unsupported f_bits={f_bits}")


def row_words_v2(d: int, code: str) -> int:
    V, _L, kS_c, f_bits, W = CODE_SPECS_V2[code]
    nfull, r = divmod(d, 256)
    if r == 0:
        return nfull * W
    wc, wf = ring_word_counts_v2(r // V, kS_c, f_bits)
    return nfull * W + wc + wf


def index_name_for_shards_v2(shards_meta: list[dict[str, Any]]) -> str:
    fn = str(shards_meta[0]["file"])
    m = _SHARD_STEM_RE.match(fn)
    if m:
        return f"{m.group(1)}{SAFETENSORS_EXT}.index.json"
    if fn.endswith(SAFETENSORS_EXT):
        return f"{fn[:-len(SAFETENSORS_EXT)]}{SAFETENSORS_EXT}.index.json"
    return SAFETENSORS_INDEX_NAME


def quantization_config_v2(snapshot: str = "2.0", manifest: str = MANIFEST_NAME) -> dict[str, str]:
    return {
        "quant_method": QUANT_METHOD,
        "version": str(snapshot),
        "tile_order": TILE_ORDER_V2,
        "manifest": str(manifest),
    }


def logical_weights_sha256_v2(tensor_sha256: dict[str, str], tensors: dict[str, dict[str, Any]]) -> str:
    """FORMAT.md §1.2: layout-invariant, float-free weights_sha256 for container version 2."""
    logical: dict[str, dict[str, Any]] = {}
    for name in sorted(tensors):
        rec = tensors[name]
        ent: dict[str, Any] = {}
        for k, v in rec.items():
            if k in ("parts", "shard"):
                continue
            if k == "unit" and type(v) in (int, float):
                fv = float(v)
                if not math.isfinite(fv):
                    raise FitqFormatError(f"tensors[{name!r}].unit is non-finite: {v!r}")
                ent[k] = struct.pack(">f", fv).hex()
            else:
                ent[k] = v
        logical[name] = ent
    preimage = canonical_json({"tensor_sha256": tensor_sha256, "tensors": logical}).encode("ascii")
    return hashlib.sha256(preimage).hexdigest()


def stored_signature_v2(raw_text: bytes) -> tuple[str, str]:
    """Compute stored vs expected meta.signature directly from canonical fitq_manifest.json bytes."""
    top = _object_member_spans(raw_text, 0)
    if "meta" not in top:
        raise FitqFormatError("manifest missing top-level 'meta'")
    meta_s, _ = top["meta"]
    msp = _object_member_spans(raw_text, meta_s)
    if "signature" not in msp:
        raise FitqFormatError("manifest missing 'meta.signature'")
    a, b = msp["signature"]
    quoted = raw_text[a:b]
    if len(quoted) != 66 or quoted[:1] != b'"' or quoted[-1:] != b'"':
        raise FitqFormatError("meta.signature must be a 64-character lowercase hex string")
    stored = quoted[1:-1].decode("ascii")
    if not _HEX64_RE.fullmatch(stored):
        raise FitqFormatError(f"meta.signature is not 64 lowercase hex digits: {stored!r}")
    zeroed = raw_text[: a + 1] + (b"0" * 64) + raw_text[b - 1 :]
    computed = hashlib.sha256(zeroed).hexdigest()
    return stored, computed


def safetensors_part_spec_v2(name: str, rec: dict[str, Any], pn: str) -> tuple[str, str, list[int], int, bool]:
    """Return ``(st_name, st_dtype, st_shape, nbytes, force_align_256)`` per FORMAT.md §1.3."""
    kind = rec["kind"]
    shape = rec["shape"]
    if kind == "exact" and pn == "data":
        dt = rec["dtype"]
        sh = [int(x) for x in shape]
        nb = math.prod(sh) * DTYPE_ITEMSIZE[dt]
        return name, dt, sh, nb, _needs_align_256(name, nb)
    if kind == "signs" and pn == "bits":
        nw = (int(rec["n"]) + 31) // 32
        nb = 4 * nw
        return f"{name}.signs", "U32", [nw], nb, nb >= ALIGN_V2
    if kind == "packed":
        N, K = int(shape[0]), int(shape[1])
        if pn == "streams":
            W = CODE_SPECS_V2[rec["code"]][4]
            sh = [K // 16, N // 16, W]
            return f"{name}.streams", "U32", sh, sh[0] * sh[1] * W * 4, True
        if pn == "s_row":
            return f"{name}.s_row", "F32", [N], 4 * N, True
        if pn == "out_signs":
            nw = (N + 31) // 32
            nb = 4 * nw
            return f"{name}.out_signs", "U32", [nw], nb, nb >= ALIGN_V2
    if kind == "plain8":
        N, K = int(shape[0]), int(shape[1])
        if pn == "u8":
            return f"{name}.q", "U8", [N, K], N * K, True
        if pn == "s_row":
            return f"{name}.s_row", "F32", [N], 4 * N, True
        if pn == "out_signs":
            nw = (N + 31) // 32
            nb = 4 * nw
            return f"{name}.out_signs", "U32", [nw], nb, nb >= ALIGN_V2
    if kind == "int8row":
        R, d = int(shape[0]), int(shape[1])
        if pn == "u8":
            return f"{name}.q", "U8", [R, d], R * d, True
        if pn == "scale":
            return f"{name}.scales", "F16", [R], 2 * R, True
    if kind == "packedrow":
        R, d = int(shape[0]), int(shape[1])
        if pn == "streams":
            rw = row_words_v2(d, rec["code"])
            return f"{name}.streams", "U32", [R, rw], 4 * R * rw, True
        if pn == "scale":
            return f"{name}.scales", "F16", [R], 2 * R, True
    raise FitqFormatError(f"tensors[{name!r}].parts[{pn!r}]: unsupported v2 part for kind={kind!r}")


def expected_parts_v2(rec: dict[str, Any]) -> set[str]:
    kind = rec["kind"]
    if kind == "packed":
        p = {"streams", "s_row"}
        if rec["rot_out"] > 1:
            p.add("out_signs")
        return p
    if kind == "plain8":
        p = {"u8", "s_row"}
        if rec["rot_out"] > 1:
            p.add("out_signs")
        return p
    if kind == "int8row":
        return {"u8", "scale"}
    if kind == "packedrow":
        return {"streams", "scale"}
    if kind == "exact":
        return {"data"}
    if kind == "signs":
        return {"bits"}
    raise FitqFormatError(f"unsupported v2 kind {kind!r}")


def _validate_record_v2(name: str, rec: Any, all_tensors: dict[str, Any]) -> None:
    f = f"tensors[{name!r}]"
    if type(rec) is not dict:
        raise FitqFormatError(f"{f}: record is not an object")
    kind = rec.get("kind")
    if type(kind) is not str:
        raise FitqFormatError(f"{f}.kind: not a string ({kind!r})")
    if kind in RETIRED_KINDS_V2:
        raise FitqFormatError(f"{f}.kind: retired kind {kind!r} is illegal in FITQ 2.0")
    if kind not in KIND_KEYS_V2:
        raise FitqFormatError(f"{f}.kind: unknown FITQ 2.0 kind {kind!r}")
    want_keys = COMMON_KEYS_V2 | KIND_KEYS_V2[kind]
    if set(rec) != want_keys:
        missing = sorted(want_keys - set(rec))
        extra = sorted(set(rec) - want_keys)
        raise FitqFormatError(f"{f}: invalid keys (missing={missing}, extra={extra})")
    if not _is_int(rec["layer"]):
        raise FitqFormatError(f"{f}.layer: not an integer")
    if type(rec["role"]) is not str or not rec["role"]:
        raise FitqFormatError(f"{f}.role: must be a non-empty string")
    shape = rec["shape"]
    if type(shape) is not list or not all(_is_int(x) and x >= 0 for x in shape):
        raise FitqFormatError(f"{f}.shape: invalid shape {shape!r}")
    parts = rec["parts"]
    if type(parts) is not dict or not parts:
        raise FitqFormatError(f"{f}.parts: must be a non-empty object")
    for pn, st_name in parts.items():
        if type(st_name) is not str or not st_name or is_pad_tensor_name_v2(st_name):
            raise FitqFormatError(f"{f}.parts[{pn!r}]: invalid safetensors name {st_name!r}")

    if kind == "packed" and rec["tile_order"] != TILE_ORDER_V2:
        raise FitqFormatError(f"{f}.tile_order: {rec['tile_order']!r} != {TILE_ORDER_V2!r}")

    if "code" in rec:
        code = rec["code"]
        if type(code) is not str:
            raise FitqFormatError(f"{f}.code: not a string")
        if code in LEGACY_V1_CODES:
            raise FitqFormatError(f"{f}.code: legacy FITQ 1.0 code {code!r} is illegal in container version 2")
        if code not in CODE_SPECS_V2:
            raise FitqFormatError(f"{f}.code: unknown FITQ 2.0 code {code!r}")
        if type(rec["effort"]) is not str:
            raise FitqFormatError(f"{f}.effort: must be a string")
        u = rec["unit"]
        if type(u) is not float or not (math.isfinite(u) and u > 0.0):
            raise FitqFormatError(f"{f}.unit: must be a finite positive float, got {u!r}")
        if struct.unpack("<f", struct.pack("<f", u))[0] != u:
            raise FitqFormatError(f"{f}.unit: {u!r} is not an exact IEEE-754 binary32 float")

    if kind in ("packed", "plain8"):
        if len(shape) != 2 or min(shape) < 16 or (shape[0] % 16) != 0 or (shape[1] % 16) != 0:
            raise FitqFormatError(f"{f}.shape: {shape} must be [N, K] positive multiples of 16")
        N, K = shape
        for side, dim in (("rot_in", K), ("rot_out", N)):
            b = rec[side]
            if not _is_pow2(b) or (dim % b) != 0:
                raise FitqFormatError(f"{f}.{side}: {b!r} is not a power of 2 dividing {dim}")
        si = rec["sign_in"]
        if si is not None and type(si) is not str:
            raise FitqFormatError(f"{f}.sign_in: must be string or null")
        if (si is None) != (rec["rot_in"] == 1):
            raise FitqFormatError(f"{f}.sign_in: {si!r} inconsistent with rot_in={rec['rot_in']}")
        if si is not None:
            srec = all_tensors.get(si)
            if type(srec) is not dict or srec.get("kind") != "signs":
                raise FitqFormatError(f"{f}.sign_in: {si!r} does not reference a signs record")
            if srec.get("n") != K or srec.get("block") != rec["rot_in"]:
                raise FitqFormatError(
                    f"{f}.sign_in: {si!r} has (n={srec.get('n')}, block={srec.get('block')}), "
                    f"expected (n={K}, block={rec['rot_in']})"
                )

    if kind in ("int8row", "packedrow"):
        if len(shape) != 2 or min(shape) < 1:
            raise FitqFormatError(f"{f}.shape: {shape} must be [R, d] with R, d >= 1")
        if kind == "packedrow":
            d = shape[1]
            V, L, kS_c, _fb, _W = CODE_SPECS_V2[rec["code"]]
            if (d % 32) != 0:
                raise FitqFormatError(f"{f}.shape: packedrow d={d} must be a multiple of 32")
            if V == 16 and (d % 64) != 0:
                raise FitqFormatError(f"{f}.shape: V=16 code {rec['code']} requires d divisible by 64 (got {d})")
            r = d % 256
            if r:
                ns = r // V
                if ns * kS_c < L or (ns % 4) != 0:
                    raise FitqFormatError(f"{f}.shape: invalid packedrow tail r={r} for code {rec['code']}")

    if kind == "exact":
        dt = rec["dtype"]
        if type(dt) is not str or dt not in DTYPE_ITEMSIZE:
            raise FitqFormatError(f"{f}.dtype: unknown exact dtype {dt!r}")
        if math.prod(shape) < 1:
            raise FitqFormatError(f"{f}.shape: exact tensor {shape} has zero elements")

    if kind == "signs":
        n, blk = rec["n"], rec["block"]
        if not _is_int(n) or n < 1 or len(shape) != 1 or shape[0] != n:
            raise FitqFormatError(f"{f}.n: invalid n={n!r} for shape={shape!r}")
        if not _is_pow2(blk) or (n % blk) != 0:
            raise FitqFormatError(f"{f}.block: {blk!r} is not a power of 2 dividing {n}")

    want_p = expected_parts_v2(rec)
    if set(parts) != want_p:
        raise FitqFormatError(f"{f}.parts: got {sorted(parts)}, expected {sorted(want_p)}")
    for pn in sorted(want_p):
        wnm, _, _, _, _ = safetensors_part_spec_v2(name, rec, pn)
        if parts[pn] != wnm:
            raise FitqFormatError(f"{f}.parts[{pn!r}]: {parts[pn]!r} != expected {wnm!r}")


def read_safetensors_header_v2(
    path: Path,
    *,
    require_fitq_alignment: bool = True,
    expected_snapshot: str | None = None,
) -> tuple[int, int, dict[str, Any], list[tuple[int, int, str]]]:
    """Read and strictly validate a FITQ 2.0 safetensors shard header.

    Returns ``(file_size, data_offset, st_header_dict, pad_spans)`` where ``pad_spans`` are
    ``(abs_start, abs_end, pad_name)``.
    """
    if not path.is_file():
        raise FitqFormatError(f"missing safetensors shard: {path}")
    file_size = path.stat().st_size
    if file_size < 8:
        raise FitqFormatError(f"{path}: shard shorter than 8 bytes ({file_size} B)")
    if require_fitq_alignment and (file_size % SHARD_ALIGN_V2) != 0:
        raise FitqFormatError(
            f"{path}: shard size {file_size} B is not a multiple of {SHARD_ALIGN_V2} B (16 KiB)"
        )
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        if hlen == 0 or 8 + hlen > file_size:
            raise FitqFormatError(f"{path}: invalid safetensors header length {hlen} for size {file_size}")
        data_offset = 8 + hlen
        if require_fitq_alignment and (data_offset % ALIGN_V2) != 0:
            raise FitqFormatError(f"{path}: data_offset {data_offset} is not {ALIGN_V2}-byte aligned")
        raw = f.read(hlen)
    if require_fitq_alignment:
        if raw != raw.lstrip(b" \t\r\n"):
            raise FitqFormatError(f"{path}: unexpected leading whitespace in safetensors header")
        raw_trimmed = raw.rstrip(b" ")
        pad_len = len(raw) - len(raw_trimmed)
        if not raw_trimmed.endswith(b"}") or pad_len >= ALIGN_V2:
            raise FitqFormatError(
                f"{path}: safetensors header padding ({pad_len} B) violates minimal {ALIGN_V2}-byte alignment"
            )
    try:
        hdr = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, ValueError) as exc:
        raise FitqFormatError(f"{path}: invalid safetensors header JSON: {exc}") from None
    if type(hdr) is not dict:
        raise FitqFormatError(f"{path}: safetensors header must be a JSON object")
    if "__metadata__" in hdr:
        smeta_any = hdr["__metadata__"]
        if type(smeta_any) is not dict or not all(
            type(k) is str and type(v) is str for k, v in smeta_any.items()
        ):
            raise FitqFormatError(
                f"{path}: safetensors __metadata__ must be an object mapping strings to strings"
            )
    if require_fitq_alignment:
        smeta = hdr.get("__metadata__")
        if type(smeta) is not dict or smeta.get("format") != QUANT_METHOD:
            raise FitqFormatError(f"{path}: safetensors __metadata__ missing format={QUANT_METHOD!r}")
        if smeta.get("tile_order") != TILE_ORDER_V2:
            raise FitqFormatError(
                f"{path}: safetensors __metadata__.tile_order {smeta.get('tile_order')!r} != {TILE_ORDER_V2!r}"
            )
        if "manifest" in smeta and smeta["manifest"] != MANIFEST_NAME:
            raise FitqFormatError(
                f"{path}: safetensors __metadata__.manifest {smeta['manifest']!r} != {MANIFEST_NAME!r}"
            )
        for vkey in ("version", "snapshot"):
            if vkey in smeta:
                vval = smeta[vkey]
                if vval not in VALID_SNAPSHOTS_V2:
                    raise FitqFormatError(
                        f"{path}: safetensors __metadata__.{vkey} {vval!r} not in {sorted(VALID_SNAPSHOTS_V2)}"
                    )
                if expected_snapshot is not None and vval != expected_snapshot:
                    raise FitqFormatError(
                        f"{path}: safetensors __metadata__.{vkey} {vval!r} != manifest snapshot {expected_snapshot!r}"
                    )

    data_len = file_size - data_offset
    spans: list[tuple[int, int, str]] = []
    pad_spans: list[tuple[int, int, str]] = []
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if type(v) is not dict:
            raise FitqFormatError(f"{path}: safetensors entry {k!r} is not an object")
        dt, sh, offs = v.get("dtype"), v.get("shape"), v.get("data_offsets")
        if type(dt) is not str or dt not in DTYPE_ITEMSIZE:
            raise FitqFormatError(f"{path}: entry {k!r} invalid dtype {dt!r}")
        if type(sh) is not list or not all(_is_int(x) and x >= 0 for x in sh):
            raise FitqFormatError(f"{path}: entry {k!r} invalid shape {sh!r}")
        if (
            type(offs) is not list
            or len(offs) != 2
            or not (_is_int(offs[0]) and _is_int(offs[1]))
            or not (0 <= offs[0] <= offs[1] <= data_len)
        ):
            raise FitqFormatError(f"{path}: entry {k!r} invalid data_offsets {offs!r} (data_len={data_len})")
        nb = offs[1] - offs[0]
        want_nb = math.prod(sh) * DTYPE_ITEMSIZE[dt]
        if nb != want_nb:
            raise FitqFormatError(f"{path}: entry {k!r} byte span {nb} != shape*itemsize {want_nb}")
        if is_pad_tensor_name_v2(k):
            if dt != "U8" or len(sh) != 1:
                raise FitqFormatError(f"{path}: pad tensor {k!r} must be 1D U8, got {dt} {sh}")
            pad_spans.append((data_offset + offs[0], data_offset + offs[1], k))
        elif require_fitq_alignment:
            if _needs_align_256(k, nb) and (offs[0] % ALIGN_V2) != 0:
                raise FitqFormatError(
                    f"{path}: tensor {k!r} offset {offs[0]} is not {ALIGN_V2}-byte aligned"
                )
        spans.append((offs[0], offs[1], k))

    spans.sort(key=lambda x: (x[0], x[1]))
    pos = 0
    for idx, (s0, s1, k) in enumerate(spans):
        if s0 != pos:
            raise FitqFormatError(f"{path}: tensor {k!r} offset {s0} != contiguous {pos}")
        if require_fitq_alignment and k == SHARD_PAD_TENSOR and idx != len(spans) - 1:
            raise FitqFormatError(f"{path}: {SHARD_PAD_TENSOR!r} must be the final data span in shard")
        pos = s1
    if pos != data_len:
        raise FitqFormatError(f"{path}: tensors end at {pos} != data_len {data_len}")
    return file_size, data_offset, hdr, pad_spans


def read_fitq_v2_manifest(
    manifest_path: Path,
    *,
    allow_trim: bool = False,
    check_shards: bool = True,
    check_index: bool = True,
) -> dict[str, Any]:
    """Read and strictly validate a FITQ 2.0 manifest, shard headers, and safetensors index."""
    folder = manifest_path.parent
    try:
        raw_text = manifest_path.read_bytes()
    except OSError as exc:
        raise FitqFormatError(f"{manifest_path}: cannot read manifest: {exc}") from None
    try:
        hdr = json.loads(
            raw_text.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, ValueError) as exc:
        raise FitqFormatError(f"{manifest_path}: invalid JSON: {exc}") from None
    if type(hdr) is not dict:
        raise FitqFormatError(f"{manifest_path}: root must be a JSON object")
    if canonical_json(hdr).encode("ascii") != raw_text:
        raise FitqFormatError(f"{manifest_path}: manifest is not in canonical ASCII JSON form")

    want_top = {"format", "meta", "tensors", "tile_order", "version"}
    if set(hdr) != want_top:
        raise FitqFormatError(f"{manifest_path}: top-level keys {sorted(hdr)} != {sorted(want_top)}")
    if hdr["format"] != FORMAT_NAME or not _is_int(hdr["version"]) or hdr["version"] != FORMAT_VERSION_20:
        raise FitqFormatError(
            f"{manifest_path}: expected format={FORMAT_NAME!r} version=2, got {hdr['format']!r} v{hdr['version']!r}"
        )
    if hdr["tile_order"] != TILE_ORDER_V2:
        raise FitqFormatError(f"{manifest_path}: tile_order {hdr['tile_order']!r} != {TILE_ORDER_V2!r}")

    meta = hdr["meta"]
    tensors = hdr["tensors"]
    if type(meta) is not dict or type(tensors) is not dict or not tensors:
        raise FitqFormatError(f"{manifest_path}: meta and non-empty tensors objects required")

    snapshot = meta.get("snapshot")
    if snapshot not in VALID_SNAPSHOTS_V2:
        raise FitqFormatError(f"{manifest_path}: unsupported meta.snapshot {snapshot!r} (expected '2.0' or '2.0-dev')")

    for forbidden in ("sizes", "stats"):
        if forbidden in meta:
            raise FitqFormatError(f"{manifest_path}: forbidden key meta.{forbidden} in FITQ 2.0 manifest")

    names = meta.get("names")
    if (
        type(names) is not dict
        or set(names) != {"embedding", "experts", "head", "layers"}
        or not all(type(names[k]) is str and names[k] for k in names)
    ):
        raise FitqFormatError(
            f"{manifest_path}: meta.names must specify non-empty strings for embedding, experts, head, layers"
        )

    if "optional_extensions" in meta and type(meta["optional_extensions"]) is not dict:
        raise FitqFormatError(f"{manifest_path}: meta.optional_extensions must be a JSON object")

    if "required_features" in meta:
        rf = meta["required_features"]
        if not (type(rf) is list and all(type(x) is str and x for x in rf) and rf == sorted(set(rf))):
            raise FitqFormatError(f"{manifest_path}: malformed meta.required_features {rf!r}")
        unknown = [x for x in rf if x not in KNOWN_REQUIRED_FEATURES_V2]
        if unknown:
            raise FitqFormatError(f"{manifest_path}: unsupported meta.required_features {unknown!r}")

    if "partial" not in meta:
        raise FitqFormatError(f"{manifest_path}: meta.partial is required in FITQ 2.0 (null or {{'layers': [...]}})")
    partial = meta["partial"]
    if partial is not None:
        if not (
            type(partial) is dict
            and set(partial) in ({"layers"}, {"layers", "ends"})
            and type(partial["layers"]) is list
            and partial["layers"]
            and all(_is_int(x) and x >= 0 for x in partial["layers"])
            and partial["layers"] == sorted(set(partial["layers"]))
            and partial.get("ends", True) is True
        ):
            raise FitqFormatError(f"{manifest_path}: malformed meta.partial {partial!r}")
        keep_layers = set(partial["layers"])
        ends = partial.get("ends", False)
        for tn, te in sorted(tensors.items()):
            if type(te) is dict and _is_int(te.get("layer")):
                if te["layer"] not in keep_layers and not (
                    ends and (te["layer"] == -1 or te.get("role") in TABLE_ROLES)
                ):
                    raise FitqFormatError(
                        f"{manifest_path}: tensor {tn!r} (layer {te['layer']}) outside meta.partial layers"
                    )

    if meta.get("trim") is not None and not allow_trim:
        raise FitqFormatError(f"{manifest_path}: trimmed checkpoint (meta.trim={meta['trim']!r}) is not complete")

    if "a8_block_size" in meta:
        a8 = meta["a8_block_size"]
        if a8 is not None and not (_is_pow2(a8) and a8 >= 16):
            raise FitqFormatError(f"{manifest_path}: meta.a8_block_size must be null or power of 2 >= 16, got {a8!r}")

    shards = meta.get("shards")
    if type(shards) is not list or not shards:
        raise FitqFormatError(f"{manifest_path}: meta.shards must be a non-empty list")
    seen_files: set[str] = set()
    for si, sm in enumerate(shards):
        if type(sm) is not dict:
            raise FitqFormatError(f"{manifest_path}: meta.shards[{si}] must be an object")
        extra = set(sm) - {"file", "bytes", "data_offset", "sha256", "group"}
        if extra:
            raise FitqFormatError(f"{manifest_path}: meta.shards[{si}] unknown keys {sorted(extra)}")
        fn, nb, doff, sha, grp = sm.get("file"), sm.get("bytes"), sm.get("data_offset"), sm.get("sha256"), sm.get("group")
        if (
            type(fn) is not str
            or not _PLAIN_NAME_RE.fullmatch(fn)
            or fn in (".", "..")
            or not fn.endswith(SAFETENSORS_EXT)
        ):
            raise FitqFormatError(f"{manifest_path}: meta.shards[{si}].file invalid: {fn!r}")
        if fn in seen_files:
            raise FitqFormatError(f"{manifest_path}: duplicate shard filename {fn!r}")
        seen_files.add(fn)
        if not _is_int(nb) or nb <= 0 or (nb % SHARD_ALIGN_V2) != 0:
            raise FitqFormatError(f"{manifest_path}: meta.shards[{si}].bytes invalid ({nb!r})")
        if not _is_int(doff) or doff <= 0 or (doff % ALIGN_V2) != 0 or doff >= nb:
            raise FitqFormatError(f"{manifest_path}: meta.shards[{si}].data_offset invalid ({doff!r})")
        if type(sha) is not str or not _HEX64_RE.fullmatch(sha):
            raise FitqFormatError(f"{manifest_path}: meta.shards[{si}].sha256 invalid ({sha!r})")
        if grp is not None and not (type(grp) is str and grp):
            raise FitqFormatError(f"{manifest_path}: meta.shards[{si}].group must be non-empty string")

    # Validate meta.source_files syntax
    sf_meta = meta.get("source_files")
    if sf_meta is not None:
        if type(sf_meta) is not dict:
            raise FitqFormatError(f"{manifest_path}: meta.source_files must be an object")
        for fn, ent in sf_meta.items():
            if (
                type(fn) is not str
                or not _PLAIN_NAME_RE.fullmatch(fn)
                or fn in (".", "..", MANIFEST_NAME)
                or fn.endswith(".fitq")
                or fn.endswith(".fitq.shard")
                or fn.endswith(SAFETENSORS_EXT)
                or fn.endswith(SAFETENSORS_EXT + ".index.json")
            ):
                raise FitqFormatError(f"{manifest_path}: illegal filename in meta.source_files: {fn!r}")
            if (
                type(ent) is not dict
                or set(ent) != {"bytes", "sha256"}
                or not _is_int(ent["bytes"])
                or ent["bytes"] < 0
                or type(ent["sha256"]) is not str
                or not _HEX64_RE.fullmatch(ent["sha256"])
            ):
                raise FitqFormatError(f"{manifest_path}: invalid meta.source_files[{fn!r}] entry")

    # Validate tensor records + shard assignment counts
    shard_counts = [0] * len(shards)
    for tn in sorted(tensors):
        rec = tensors[tn]
        _validate_record_v2(tn, rec, tensors)
        si = rec["shard"]
        if not _is_int(si) or si < 0 or si >= len(shards):
            raise FitqFormatError(f"{manifest_path}: tensors[{tn!r}].shard={si!r} out of range 0..{len(shards) - 1}")
        shard_counts[si] += 1
    empty_shards = [i for i, c in enumerate(shard_counts) if c == 0]
    if empty_shards:
        raise FitqFormatError(f"{manifest_path}: empty shard(s) with zero assigned tensors: {empty_shards}")

    # Verify cryptographic manifest integrity: tensor_sha256 keys, weights_sha256, signature
    tsha = meta.get("tensor_sha256")
    if type(tsha) is not dict or set(tsha) != set(tensors):
        raise FitqFormatError(f"{manifest_path}: meta.tensor_sha256 keys must match tensors exactly")
    for tn, hv in tsha.items():
        if type(hv) is not str or not _HEX64_RE.fullmatch(hv):
            raise FitqFormatError(f"{manifest_path}: invalid meta.tensor_sha256[{tn!r}]")

    stored_sig, comp_sig = stored_signature_v2(raw_text)
    if stored_sig != comp_sig:
        raise FitqFormatError(
            f"{manifest_path}: meta.signature mismatch ({stored_sig[:16]} != {comp_sig[:16]})"
        )
    comp_wsha = logical_weights_sha256_v2(tsha, tensors)
    if meta.get("weights_sha256") != comp_wsha:
        raise FitqFormatError(
            f"{manifest_path}: meta.weights_sha256 mismatch "
            f"({str(meta.get('weights_sha256'))[:16]} != {comp_wsha[:16]})"
        )

    shard_headers: list[dict[str, Any]] = []
    shard_pad_spans: list[list[tuple[int, int, str]]] = []
    expected_wm: dict[str, str] = {}
    part_locs: dict[str, dict[str, tuple[int, int, int]]] = {}  # tname -> {pn: (shard_idx, abs_off, nb)}
    total_payload_bytes = 0

    if check_shards:
        for si, sm in enumerate(shards):
            sp = folder / sm["file"]
            sz, doff, st_hdr, pad_spans = read_safetensors_header_v2(
                sp, require_fitq_alignment=True, expected_snapshot=snapshot
            )
            if sz != sm["bytes"]:
                raise FitqFormatError(
                    f"{sp}: shard size {sz} B != manifest meta.shards[{si}].bytes {sm['bytes']} B"
                )
            if doff != sm["data_offset"]:
                raise FitqFormatError(
                    f"{sp}: shard data_offset {doff} != manifest meta.shards[{si}].data_offset {sm['data_offset']}"
                )
            shard_headers.append(st_hdr)
            shard_pad_spans.append(pad_spans)

        per_shard_keys: list[set[str]] = [set() for _ in range(len(shards))]
        for tn in sorted(tensors):
            rec = tensors[tn]
            si = rec["shard"]
            st_hdr = shard_headers[si]
            doff = shards[si]["data_offset"]
            fname = shards[si]["file"]
            locs: dict[str, tuple[int, int, int]] = {}
            for pn, st_name in sorted(rec["parts"].items()):
                if st_name not in st_hdr or is_pad_tensor_name_v2(st_name):
                    raise FitqFormatError(f"tensors[{tn!r}].parts[{pn!r}]: missing {st_name!r} in {fname!r}")
                ent = st_hdr[st_name]
                s0, s1 = ent["data_offsets"]
                nb = s1 - s0
                wnm, wdt, wsh, wnb, _ = safetensors_part_spec_v2(tn, rec, pn)
                if st_name != wnm or ent["dtype"] != wdt or ent["shape"] != wsh or nb != wnb:
                    raise FitqFormatError(
                        f"tensors[{tn!r}].parts[{pn!r}]: shard has ({ent['dtype']}, {ent['shape']}, {nb}B) "
                        f"!= expected ({wdt}, {wsh}, {wnb}B)"
                    )
                if st_name in expected_wm:
                    raise FitqFormatError(f"duplicate safetensors key {st_name!r}")
                expected_wm[st_name] = fname
                per_shard_keys[si].add(st_name)
                locs[pn] = (si, doff + s0, nb)
                total_payload_bytes += nb
            part_locs[tn] = locs

        for si, (sm, st_hdr) in enumerate(zip(shards, shard_headers)):
            actual = {k for k in st_hdr if k != "__metadata__" and not is_pad_tensor_name_v2(k)}
            if actual != per_shard_keys[si]:
                extra = sorted(actual - per_shard_keys[si])[:3]
                raise FitqFormatError(f"shard {sm['file']!r} has unlisted safetensors keys {extra}")

        if check_index:
            idx_name = index_name_for_shards_v2(shards)
            idx_path = folder / idx_name
            if not idx_path.is_file():
                raise FitqFormatError(f"{folder}: missing safetensors index file {idx_name!r}")
            try:
                idx_doc = json.loads(
                    idx_path.read_text(encoding="utf-8"),
                    object_pairs_hook=_reject_duplicate_keys,
                    parse_constant=_reject_json_constant,
                )
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                raise FitqFormatError(f"{idx_path}: unreadable index JSON: {exc}") from None
            if type(idx_doc) is not dict or type(idx_doc.get("weight_map")) is not dict or type(idx_doc.get("metadata")) is not dict:
                raise FitqFormatError(f"{idx_path}: must contain 'metadata' and 'weight_map' objects")
            if idx_doc["weight_map"] != expected_wm:
                raise FitqFormatError(f"{idx_path}: weight_map does not match fitq_manifest.json")
            idx_meta = idx_doc["metadata"]
            if "total_size" in idx_meta:
                ts = idx_meta["total_size"]
                if not _is_int(ts) or ts != total_payload_bytes:
                    raise FitqFormatError(
                        f"{idx_path}: metadata.total_size {ts!r} != actual payload {total_payload_bytes}"
                    )
            if "format" in idx_meta and idx_meta["format"] != QUANT_METHOD:
                raise FitqFormatError(f"{idx_path}: metadata.format {idx_meta['format']!r} != {QUANT_METHOD!r}")
            if "tile_order" in idx_meta and idx_meta["tile_order"] != TILE_ORDER_V2:
                raise FitqFormatError(
                    f"{idx_path}: metadata.tile_order {idx_meta['tile_order']!r} != {TILE_ORDER_V2!r}"
                )
            if "manifest" in idx_meta and idx_meta["manifest"] != MANIFEST_NAME:
                raise FitqFormatError(
                    f"{idx_path}: metadata.manifest {idx_meta['manifest']!r} != {MANIFEST_NAME!r}"
                )
            for vkey in ("version", "snapshot"):
                if vkey in idx_meta and idx_meta[vkey] != snapshot:
                    raise FitqFormatError(
                        f"{idx_path}: metadata.{vkey} {idx_meta[vkey]!r} != manifest snapshot {snapshot!r}"
                    )

    return {
        "folder": folder,
        "manifest_path": manifest_path,
        "manifest": hdr,
        "meta": meta,
        "tensors": tensors,
        "shards": shards,
        "shard_headers": shard_headers,
        "shard_pad_spans": shard_pad_spans,
        "part_locs": part_locs,
        "weight_map": expected_wm,
        "total_payload_bytes": total_payload_bytes,
    }


def _encode_padded_st_header_v2(hdr_dict: dict[str, Any]) -> bytes:
    raw = canonical_json(hdr_dict).encode("utf-8")
    pad = (ALIGN_V2 - ((8 + len(raw)) % ALIGN_V2)) % ALIGN_V2
    return raw + (b" " * pad)


def build_safetensors_shard_layout_v2(
    items: list[tuple[str, str, str, str, list[int], int, bool]],
    *,
    snapshot: str = "2.0",
    manifest_name: str = MANIFEST_NAME,
) -> dict[str, Any]:
    """Deterministic 256 B / 16 KiB aligned FITQ 2.0 safetensors shard layout (exact FORMAT.md §1.1 & §7)."""
    seen_st: set[str] = set()
    for _ln, _pn, st_name, _dt, _sh, nb, _fa in items:
        if not st_name or st_name == "__metadata__" or is_pad_tensor_name_v2(st_name):
            raise FitqFormatError(f"illegal FITQ 2.0 safetensors tensor name {st_name!r}")
        if st_name in seen_st:
            raise FitqFormatError(f"duplicate safetensors tensor name {st_name!r} in shard")
        if nb < 0:
            raise FitqFormatError(f"negative tensor byte count {nb} for {st_name!r}")
        seen_st.add(st_name)

    b1 = sorted((it for it in items if it[5] % ALIGN_V2 == 0), key=lambda it: it[2])
    b2 = sorted((it for it in items if it[5] % ALIGN_V2 != 0 and _needs_align_256(it[2], it[5], it[6])), key=lambda it: it[2])
    b3 = sorted((it for it in items if it[5] % ALIGN_V2 != 0 and not _needs_align_256(it[2], it[5], it[6])), key=lambda it: it[2])

    st_hdr_base: dict[str, Any] = {
        "__metadata__": {
            "format": QUANT_METHOD,
            "manifest": str(manifest_name),
            "tile_order": TILE_ORDER_V2,
            "version": str(snapshot),
        }
    }
    rel_offsets: dict[tuple[str, str], int] = {}
    ordered_parts: list[tuple[str, str, int, int]] = []  # (ln, pn, rel_start, nb)
    pos = 0
    pad_idx = 0
    payload_bytes = 0

    for bucket, require_align in ((b1, True), (b2, True), (b3, False)):
        for ln, pn, st_name, st_dtype, st_shape, nb, _fa in bucket:
            if require_align and (pos % ALIGN_V2) != 0:
                pad_n = ALIGN_V2 - (pos % ALIGN_V2)
                pname = f"{PAD_TENSOR_PREFIX}{pad_idx}"
                pad_idx += 1
                st_hdr_base[pname] = {
                    "dtype": "U8",
                    "shape": [pad_n],
                    "data_offsets": [pos, pos + pad_n],
                }
                pos += pad_n
            st_hdr_base[st_name] = {
                "dtype": st_dtype,
                "shape": list(st_shape),
                "data_offsets": [pos, pos + nb],
            }
            rel_offsets[(ln, pn)] = pos
            ordered_parts.append((ln, pn, pos, nb))
            pos += nb
            payload_bytes += nb

    data_end = pos
    hdr0 = _encode_padded_st_header_v2(st_hdr_base)
    tot0 = 8 + len(hdr0) + data_end
    final_hdr_dict: dict[str, Any] | None = None
    final_hdr_bytes: bytes | None = None
    spad_final = 0

    if tot0 % SHARD_ALIGN_V2 == 0:
        final_hdr_dict = st_hdr_base
        final_hdr_bytes = hdr0
        spad_final = 0
    else:
        for extra_pages in (0, 1, 2):
            spad = ((SHARD_ALIGN_V2 - (tot0 % SHARD_ALIGN_V2)) % SHARD_ALIGN_V2) + extra_pages * SHARD_ALIGN_V2
            if spad == 0:
                spad = SHARD_ALIGN_V2
            for _ in range(8):
                cand = dict(st_hdr_base)
                cand[SHARD_PAD_TENSOR] = {
                    "dtype": "U8",
                    "shape": [spad],
                    "data_offsets": [data_end, data_end + spad],
                }
                hb = _encode_padded_st_header_v2(cand)
                tot = 8 + len(hb) + data_end + spad
                if tot % SHARD_ALIGN_V2 == 0:
                    final_hdr_dict = cand
                    final_hdr_bytes = hb
                    spad_final = spad
                    break
                base_rem = (8 + len(hb) + data_end) % SHARD_ALIGN_V2
                need = (SHARD_ALIGN_V2 - base_rem) % SHARD_ALIGN_V2
                spad_next = need + extra_pages * SHARD_ALIGN_V2
                if spad_next == 0:
                    spad_next = SHARD_ALIGN_V2
                if spad_next == spad:
                    break
                spad = spad_next
            if final_hdr_bytes is not None:
                break

    if final_hdr_bytes is None or final_hdr_dict is None:
        raise FitqFormatError(f"internal: failed to converge 16 KiB shard alignment for data_end={data_end}")

    data_offset = 8 + len(final_hdr_bytes)
    total_bytes = data_offset + data_end + spad_final
    return {
        "header_prefix": struct.pack("<Q", len(final_hdr_bytes)) + final_hdr_bytes,
        "data_offset": data_offset,
        "total_bytes": total_bytes,
        "data_end": data_end,
        "spad": spad_final,
        "part_abs_offsets": {k: data_offset + v for k, v in rel_offsets.items()},
        "ordered_parts": ordered_parts,
        "st_header": final_hdr_dict,
        "weight_names": sorted(seen_st),
        "payload_bytes": payload_bytes,
    }


def build_safetensors_index_v2(
    weight_map: dict[str, str],
    total_size: int,
    *,
    snapshot: str = "2.0",
) -> bytes:
    doc = {
        "metadata": {
            "format": QUANT_METHOD,
            "tile_order": TILE_ORDER_V2,
            "total_size": int(total_size),
            "version": str(snapshot),
        },
        "weight_map": {k: weight_map[k] for k in sorted(weight_map)},
    }
    return (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def build_manifest_v2(
    tensors_in: dict[str, dict[str, Any]],
    tensor_hashes: dict[str, str],
    shards_meta: list[dict[str, Any]],
    meta_in: dict[str, Any],
) -> tuple[bytes, dict[str, Any]]:
    """Build and sign a canonical FITQ 2.0 ``fitq_manifest.json``."""
    tensors = {n: dict(tensors_in[n]) for n in sorted(tensors_in)}
    meta = dict(meta_in)
    for k in ("sizes", "stats", "weights_sha256", "signature"):
        meta.pop(k, None)
    meta["shards"] = list(shards_meta)
    meta["tensor_sha256"] = {n: tensor_hashes[n] for n in sorted(tensor_hashes)}
    meta["weights_sha256"] = logical_weights_sha256_v2(meta["tensor_sha256"], tensors)
    meta["signature"] = "0" * 64
    doc = {
        "format": FORMAT_NAME,
        "meta": meta,
        "tensors": tensors,
        "tile_order": TILE_ORDER_V2,
        "version": FORMAT_VERSION_20,
    }
    raw_zero = canonical_json(doc).encode("ascii")
    top = _object_member_spans(raw_zero, 0)
    msp = _object_member_spans(raw_zero, top["meta"][0])
    a, b = msp["signature"]
    if raw_zero[a:b] != b'"' + (b"0" * 64) + b'"':
        raise FitqFormatError("internal: failed to locate zeroed meta.signature span")
    sig = hashlib.sha256(raw_zero).hexdigest()
    meta["signature"] = sig
    signed = raw_zero[: a + 1] + sig.encode("ascii") + raw_zero[b - 1 :]
    if canonical_json(doc).encode("ascii") != signed:
        raise FitqFormatError("internal: signed FITQ 2.0 manifest is not canonical")
    return signed, doc


def _verify_v2_tensor_values(f: Any, name: str, rec: dict[str, Any], locs: dict[str, tuple[int, int, int]]) -> None:
    """Streaming pure-Python value integrity checks matching upstream FORMAT.md §1.2-§1.3 & reader2."""
    _check_little_endian()
    kind = rec["kind"]

    if "s_row" in locs:
        _, off, nb = locs["s_row"]
        f.seek(off)
        rem = nb
        chunk_sz = (COPY_CHUNK // 4) * 4
        while rem > 0:
            buf = f.read(min(chunk_sz, rem))
            if len(buf) != min(chunk_sz, rem):
                raise FitqFormatError(f"unexpected EOF checking s_row of {name!r}")
            arr = array("I")
            arr.frombytes(buf)
            for u in arr:
                exp = (u >> 23) & 0xFF
                if exp == 0xFF:
                    raise FitqFormatError(f"tensors[{name!r}].s_row: non-finite FP32 row scale")
                if exp == 0:
                    raise FitqFormatError(f"tensors[{name!r}].s_row: zero or subnormal FP32 row scale")
            rem -= len(buf)

    if "scale" in locs:
        _, off, nb = locs["scale"]
        f.seek(off)
        rem = nb
        chunk_sz = (COPY_CHUNK // 2) * 2
        while rem > 0:
            buf = f.read(min(chunk_sz, rem))
            if len(buf) != min(chunk_sz, rem):
                raise FitqFormatError(f"unexpected EOF checking scale of {name!r}")
            arr = array("H")
            arr.frombytes(buf)
            for u in arr:
                if (u & 0x7C00) == 0x7C00:
                    raise FitqFormatError(f"tensors[{name!r}].scale: non-finite FP16 scale")
                if (u & 0x7FFF) == 0:
                    raise FitqFormatError(f"tensors[{name!r}].scale: zero FP16 scale")
            rem -= len(buf)

    for pn in ("out_signs", "bits"):
        if pn in locs:
            n = rec["shape"][0]
            rem_bits = n % 32
            if rem_bits:
                _, off, nb = locs[pn]
                f.seek(off + nb - 4)
                (last_w,) = struct.unpack("<I", f.read(4))
                if last_w >> rem_bits:
                    raise FitqFormatError(f"tensors[{name!r}].{pn}: non-zero unused high sign bits")

    if kind == "exact" and rec["dtype"] == "BOOL":
        _, off, nb = locs["data"]
        f.seek(off)
        rem = nb
        while rem > 0:
            buf = f.read(min(COPY_CHUNK, rem))
            if not buf:
                raise FitqFormatError(f"unexpected EOF checking BOOL data of {name!r}")
            if max(buf) > 1:
                raise FitqFormatError(f"tensors[{name!r}]: BOOL byte other than 0 or 1")
            rem -= len(buf)

    if kind == "packedrow":
        R, d = rec["shape"]
        nfull, r = divmod(d, 256)
        if r:
            V, _L, kS_c, f_bits, W = CODE_SPECS_V2[rec["code"]]
            ns = r // V
            wc, wf = ring_word_counts_v2(ns, kS_c, f_bits)
            cpad = 32 * wc - ns * kS_c
            cpad_mask = ((1 << cpad) - 1) if cpad else 0
            check_f1 = (f_bits == 1) and ((ns % 8) == 4)
            check_f3 = (f_bits == 3) and ((ns % 8) == 4)
            if cpad_mask or check_f1 or check_f3:
                rw = nfull * W + wc + wf
                row_bytes = rw * 4
                tail_word_off = nfull * W
                _, off, _nb = locs["streams"]
                f.seek(off)
                rows_per_chunk = max(1, COPY_CHUNK // row_bytes)
                done_rows = 0
                while done_rows < R:
                    take = min(rows_per_chunk, R - done_rows)
                    buf = f.read(take * row_bytes)
                    if len(buf) != take * row_bytes:
                        raise FitqFormatError(f"unexpected EOF checking packedrow tail pad bits of {name!r}")
                    arr = array("I")
                    arr.frombytes(buf)
                    for ri in range(take):
                        base_w = ri * rw + tail_word_off
                        if cpad_mask and (arr[base_w + wc - 1] & cpad_mask):
                            raise FitqFormatError(f"tensors[{name!r}].streams: non-zero coarse pad bits in tail")
                        if check_f1 and (arr[base_w + wc + wf - 1] & 0xF0F0F0F0):
                            raise FitqFormatError(f"tensors[{name!r}].streams: non-zero f1 fine pad bits in tail")
                        if check_f3 and ((arr[base_w + wc + wf - 2] | arr[base_w + wc + wf - 1]) & 0xC0C0C0C0):
                            raise FitqFormatError(f"tensors[{name!r}].streams: non-zero f3 fine pad bits in tail")
                    done_rows += take


def _verify_v2_payloads(info: dict[str, Any], *, quiet: bool = False) -> None:
    """Full byte-level FITQ 2.0 cryptographic + padding + value verification."""
    folder: Path = info["folder"]
    shards: list[dict[str, Any]] = info["shards"]
    tensors: dict[str, dict[str, Any]] = info["tensors"]
    tsha_map: dict[str, str] = info["meta"]["tensor_sha256"]
    part_locs: dict[str, dict[str, tuple[int, int, int]]] = info["part_locs"]
    pad_spans_all: list[list[tuple[int, int, str]]] = info["shard_pad_spans"]

    by_shard: list[list[str]] = [[] for _ in range(len(shards))]
    for tn in sorted(tensors):
        by_shard[tensors[tn]["shard"]].append(tn)

    total_shard_bytes = sum(int(sm["bytes"]) for sm in shards)
    done_bytes = 0
    t0 = time.monotonic()
    last_print = t0

    for si, sm in enumerate(shards):
        sp = folder / sm["file"]
        # 1. Sequential pass: full-shard SHA-256 + verify all pad spans are zero
        pad_spans = sorted(pad_spans_all[si])
        pad_idx = 0
        sh = hashlib.sha256()
        pos = 0
        with open(sp, "rb") as f:
            while True:
                buf = f.read(COPY_CHUNK)
                if not buf:
                    break
                sh.update(buf)
                end = pos + len(buf)
                while pad_idx < len(pad_spans) and pad_spans[pad_idx][1] <= pos:
                    pad_idx += 1
                j = pad_idx
                while j < len(pad_spans) and pad_spans[j][0] < end:
                    ps, pe, pn = pad_spans[j]
                    lo = max(ps, pos) - pos
                    hi = min(pe, end) - pos
                    if not _is_all_zero(buf[lo:hi]):
                        raise FitqFormatError(f"{sp}: non-zero padding bytes in {pn!r}")
                    j += 1
                pos = end
                done_bytes += len(buf)
                now = time.monotonic()
                if not quiet and now - last_print >= 1.0:
                    dt = max(now - t0, 1e-6)
                    rate = done_bytes / dt
                    pct = 100.0 * done_bytes / max(total_shard_bytes, 1)
                    eta = (total_shard_bytes - done_bytes) / max(rate, 1.0)
                    print(
                        f"\r[verify] {pct:5.1f}%  {_fmt_bytes(done_bytes)} / {_fmt_bytes(total_shard_bytes)}  "
                        f"{rate / 1e6:6.1f} MB/s  ETA {_fmt_eta(eta)}   ",
                        end="",
                        flush=True,
                    )
                    last_print = now

            got_shard_sha = sh.hexdigest()
            if got_shard_sha != sm["sha256"]:
                raise FitqFormatError(
                    f"{sp}: shard SHA-256 mismatch ({got_shard_sha[:16]} != {sm['sha256'][:16]})"
                )

            # 2. Per-tensor sorted-part SHA-256 + value checks
            for tn in by_shard[si]:
                rec = tensors[tn]
                locs = part_locs[tn]
                th = hashlib.sha256()
                for pn in sorted(locs):
                    _, off, nb = locs[pn]
                    f.seek(off)
                    rem = nb
                    while rem > 0:
                        chunk = f.read(min(COPY_CHUNK, rem))
                        if not chunk:
                            raise FitqFormatError(f"{sp}: unexpected EOF reading {tn}.{pn}")
                        th.update(chunk)
                        rem -= len(chunk)
                got_tsha = th.hexdigest()
                if got_tsha != tsha_map[tn]:
                    raise FitqFormatError(
                        f"{sp}: tensor {tn!r} SHA-256 mismatch ({got_tsha[:16]} != {tsha_map[tn][:16]})"
                    )
                _verify_v2_tensor_values(f, tn, rec, locs)

    if not quiet:
        print(
            f"\r[verify] 100.0%  {len(shards)} shard(s), {_fmt_bytes(total_shard_bytes)} verified "
            f"in {_fmt_eta(time.monotonic() - t0)}               "
        )

    sf_meta = info["meta"].get("source_files")
    if isinstance(sf_meta, dict):
        for fname, ent in sorted(sf_meta.items()):
            sf = folder / fname
            if not sf.is_file():
                raise FitqFormatError(f"{folder}: missing source_file {fname!r}")
            if sf.stat().st_size != int(ent["bytes"]):
                raise FitqFormatError(f"{folder}: source_file {fname!r} size mismatch")
            if _file_sha256(sf) != str(ent["sha256"]):
                raise FitqFormatError(f"{folder}: source_file {fname!r} SHA-256 mismatch")
        if not quiet:
            print(f"[verify] Folder source_files ({len(sf_meta)}) OK")


def _check_requested_shard_v2(info: dict[str, Any], requested_shard: str | None) -> None:
    if requested_shard is None:
        return
    known = {sm["file"] for sm in info["shards"]}
    if requested_shard not in known:
        raise FitqFormatError(
            f"{info['folder'] / requested_shard}: shard is not registered in {MANIFEST_NAME}"
        )


def _inspect_v2(manifest_path: Path, requested_shard: str | None = None) -> int:
    info = read_fitq_v2_manifest(manifest_path, allow_trim=True, check_shards=True, check_index=True)
    _check_requested_shard_v2(info, requested_shard)
    meta = info["meta"]
    tensors = info["tensors"]
    shards = info["shards"]
    total_shard_bytes = sum(int(sm["bytes"]) for sm in shards)

    by_kind: dict[str, int] = {}
    by_role_bytes: dict[str, int] = {}
    table_tensors: list[tuple[str, str, Any, int]] = []
    for name, e in sorted(tensors.items()):
        kind = str(e["kind"])
        role = str(e["role"])
        nbytes = sum(loc[2] for loc in info["part_locs"][name].values())
        by_kind[kind] = by_kind.get(kind, 0) + 1
        by_role_bytes[role] = by_role_bytes.get(role, 0) + nbytes
        if role in TABLE_ROLES:
            table_tensors.append((name, kind, e.get("code"), nbytes))

    print(f"Manifest     : {manifest_path}")
    print(f"Shards       : {len(shards)} shard(s), total {_fmt_bytes(total_shard_bytes)} ({total_shard_bytes:,} B)")
    print(
        f"Format       : FITQ v2 (snapshot {meta.get('snapshot')}, tile_order={TILE_ORDER_V2}, "
        f"a8_block_size={meta.get('a8_block_size', 128)})"
    )
    print(f"Source model : {meta.get('source_model', '(unspecified)')}")
    print(f"Partial      : {meta.get('partial')}")
    if meta.get("trim") is not None:
        print(f"Trim         : {meta.get('trim')} (NON-COMPLETE)")
    print(f"Tensors      : {len(tensors):,}  kinds={by_kind}")
    print(f"weights_sha  : {meta['weights_sha256']}")
    print(f"signature    : {meta['signature']} (VALID)")
    print("Shard list   :")
    for si, sm in enumerate(shards):
        grp = f" group={sm['group']}" if "group" in sm else ""
        print(
            f"  [{si:02d}] {sm['file']:<36s} {_fmt_bytes(sm['bytes']):>10s}  "
            f"data_off={sm['data_offset']}{grp}"
        )
    print("Role bytes   :")
    for r, b in sorted(by_role_bytes.items(), key=lambda kv: -kv[1]):
        print(f"  - {r:<14s} {_fmt_bytes(b):>10s}")
    if table_tensors:
        print(f"Engram/Table : EMBEDDED ({len(table_tensors)} tensor(s))")
        for name, kind, code, nb in table_tensors:
            cinfo = f" code={code}" if code else ""
            print(f"  - {name}: {kind}{cinfo} ({_fmt_bytes(nb)})")
    else:
        print("Engram/Table : OMITTED (ready for zero-copy assembly with a FITQ 2.0 Engram pack)")
    return 0


def _verify_v2(
    manifest_path: Path,
    fast: bool,
    allow_trim: bool = False,
    requested_shard: str | None = None,
) -> int:
    info = read_fitq_v2_manifest(manifest_path, allow_trim=allow_trim, check_shards=True, check_index=True)
    _check_requested_shard_v2(info, requested_shard)
    shards = info["shards"]
    total_shard_bytes = sum(int(sm["bytes"]) for sm in shards)
    print(
        f"[verify] FITQ 2.0 manifest + signature + weights_sha256 + {len(shards)} shard header(s) + index OK "
        f"({len(info['tensors']):,} tensors, {_fmt_bytes(total_shard_bytes)})"
    )
    if not fast:
        _verify_v2_payloads(info, quiet=False)
    else:
        sf_meta = info["meta"].get("source_files")
        if isinstance(sf_meta, dict):
            folder = info["folder"]
            for fname, ent in sorted(sf_meta.items()):
                sf = folder / fname
                if not sf.is_file():
                    raise FitqFormatError(f"{folder}: missing source_file {fname!r}")
                if sf.stat().st_size != int(ent["bytes"]):
                    raise FitqFormatError(f"{folder}: source_file {fname!r} size mismatch")
            print(f"[verify] Folder source_files ({len(sf_meta)}) sizes OK")
    print("[verify] PASS")
    return 0


def _place_shard_file(
    src: Path,
    dst: Path,
    link_mode: str,
    expected_sha256: str,
    *,
    verify_copy: bool,
) -> str:
    """Place a whole untouched FITQ 2.0 shard into ``dst`` atomically using ``link_mode``.

    Returns the effective mode used: ``'symlink'``, ``'hardlink'``, or ``'copy'``.
    """
    tmp = dst.with_name(f".{dst.name}.stage.{os.getpid()}.tmp")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()

    if link_mode == "symlink":
        try:
            os.symlink(str(src.resolve()), str(tmp))
            os.replace(tmp, dst)
        except OSError as exc:
            if tmp.exists() or tmp.is_symlink():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise FitqFormatError(
                f"symlink failed for {dst.name} -> {src} ({exc}); "
                f"use --link-mode hardlink, --link-mode copy, or --link-mode auto"
            ) from None
        return "symlink"

    if link_mode == "hardlink":
        try:
            os.link(str(src.resolve()), str(tmp))
            os.replace(tmp, dst)
        except OSError as exc:
            if tmp.exists() or tmp.is_symlink():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise FitqFormatError(
                f"hardlink failed for {dst.name} -> {src} ({exc}); "
                f"hardlinks require same filesystem — use --link-mode symlink, copy, or auto"
            ) from None
        return "hardlink"

    if link_mode == "auto":
        # On Windows without Developer Mode, hardlink succeeds zero-copy without elevated privileges;
        # on POSIX, symlink works even across mount points / filesystems.
        attempts = ("hardlink", "symlink") if os.name == "nt" else ("symlink", "hardlink")
        for mode in attempts:
            try:
                if mode == "hardlink":
                    os.link(str(src.resolve()), str(tmp))
                else:
                    os.symlink(str(src.resolve()), str(tmp))
                os.replace(tmp, dst)
                return mode
            except OSError:
                if tmp.exists() or tmp.is_symlink():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                continue
        # Fallback to copy if neither link mechanism succeeded (e.g., cross-drive without symlink privilege)
        link_mode = "copy"

    # link_mode == "copy"
    h = hashlib.sha256() if verify_copy else None
    try:
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            while True:
                buf = fin.read(COPY_CHUNK)
                if not buf:
                    break
                fout.write(buf)
                if h is not None:
                    h.update(buf)
            fout.flush()
            os.fsync(fout.fileno())
        if h is not None:
            got = h.hexdigest()
            if got != expected_sha256:
                raise FitqFormatError(
                    f"corrupt shard detected while copying {src.name}: SHA-256 {got[:16]} != expected {expected_sha256[:16]}"
                )
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return "copy"


def _repack_mixed_shard_v2(
    src_shard_path: Path,
    dst_shard_path: Path,
    kept_names: list[str],
    entries_map: dict[str, dict[str, Any]],
    part_locs: dict[str, dict[str, tuple[int, int, int]]],
    tensor_hashes: dict[str, str],
    *,
    snapshot: str,
    group: str | None,
    do_verify: bool,
) -> dict[str, Any]:
    """Repack a partial/mixed FITQ 2.0 shard keeping only ``kept_names`` with strict 256 B / 16 KiB alignment."""
    items: list[tuple[str, str, str, str, list[int], int, bool]] = []
    for tn in sorted(kept_names):
        rec = entries_map[tn]
        for pn in sorted(rec["parts"]):
            st_name, st_dt, st_sh, st_nb, force_a = safetensors_part_spec_v2(tn, rec, pn)
            items.append((tn, pn, st_name, st_dt, st_sh, st_nb, force_a))

    lay = build_safetensors_shard_layout_v2(items, snapshot=snapshot, manifest_name=MANIFEST_NAME)
    tmp = dst_shard_path.with_name(f".{dst_shard_path.name}.repack.tmp")
    if tmp.exists():
        tmp.unlink()

    shard_h = hashlib.sha256()
    try:
        with open(src_shard_path, "rb") as fin, open(tmp, "wb") as fout:
            hdr_prefix = lay["header_prefix"]
            fout.write(hdr_prefix)
            shard_h.update(hdr_prefix)

            cur_rel = 0
            for ln, pn, rel_off, nb in lay["ordered_parts"]:
                if rel_off > cur_rel:
                    gap = rel_off - cur_rel
                    rem_z = gap
                    while rem_z > 0:
                        zb = _ZERO_1M[: min(rem_z, len(_ZERO_1M))]
                        fout.write(zb)
                        shard_h.update(zb)
                        rem_z -= len(zb)
                    cur_rel = rel_off
                _, src_abs, src_nb = part_locs[ln][pn]
                if src_nb != nb:
                    raise FitqFormatError(f"internal repack size mismatch for {ln}.{pn}: {src_nb} != {nb}")
                fin.seek(src_abs)
                rem = nb
                while rem > 0:
                    buf = fin.read(min(COPY_CHUNK, rem))
                    if not buf:
                        raise FitqFormatError(f"unexpected EOF repacking {ln}.{pn} from {src_shard_path}")
                    fout.write(buf)
                    shard_h.update(buf)
                    rem -= len(buf)
                cur_rel += nb

            if lay["spad"] > 0:
                rem_z = lay["spad"]
                while rem_z > 0:
                    zb = _ZERO_1M[: min(rem_z, len(_ZERO_1M))]
                    fout.write(zb)
                    shard_h.update(zb)
                    rem_z -= len(zb)

            if fout.tell() != lay["total_bytes"]:
                raise FitqFormatError(
                    f"internal repack size mismatch: wrote {fout.tell()} != expected {lay['total_bytes']}"
                )
            fout.flush()
            os.fsync(fout.fileno())

        if do_verify:
            with open(tmp, "rb") as fchk:
                for tn in sorted(kept_names):
                    th = hashlib.sha256()
                    for pn in sorted(entries_map[tn]["parts"]):
                        abs_off = lay["part_abs_offsets"][(tn, pn)]
                        _, _, nb = part_locs[tn][pn]
                        fchk.seek(abs_off)
                        rem = nb
                        while rem > 0:
                            chunk = fchk.read(min(COPY_CHUNK, rem))
                            if not chunk:
                                raise FitqFormatError(f"unexpected EOF verifying repacked {tn}.{pn}")
                            th.update(chunk)
                            rem -= len(chunk)
                    got = th.hexdigest()
                    if got != tensor_hashes[tn]:
                        raise FitqFormatError(
                            f"corrupt input detected repacking {tn!r}: {got[:16]} != {tensor_hashes[tn][:16]}"
                        )

        os.replace(tmp, dst_shard_path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise

    sm: dict[str, Any] = {
        "file": dst_shard_path.name,
        "bytes": int(lay["total_bytes"]),
        "data_offset": int(lay["data_offset"]),
        "sha256": shard_h.hexdigest(),
    }
    if group is not None:
        sm["group"] = group
    return sm


def _sync_config_quantization_config_v2(
    config_path: Path,
    snapshot: str,
    source_files: dict[str, dict[str, Any]] | None,
) -> None:
    """Ensure ``config.json`` carries the exact FITQ 2.0 ``quantization_config`` block."""
    if not config_path.is_file():
        return
    try:
        raw = config_path.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise FitqFormatError(f"{config_path}: unreadable or malformed JSON: {exc}") from None
    if type(doc) is not dict:
        raise FitqFormatError(f"{config_path}: expected top-level JSON object, got {type(doc).__name__}")
    want_qc = quantization_config_v2(snapshot=snapshot, manifest=MANIFEST_NAME)
    if doc.get("quantization_config") == want_qc:
        return
    doc["quantization_config"] = want_qc
    out_bytes = (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    tmp = config_path.with_name(f".{config_path.name}.tmp")
    tmp.write_bytes(out_bytes)
    os.replace(tmp, config_path)
    if isinstance(source_files, dict) and config_path.name in source_files:
        source_files[config_path.name] = {
            "bytes": len(out_bytes),
            "sha256": hashlib.sha256(out_bytes).hexdigest(),
        }


def _commit_staged_v2_dir(
    stage_dir: Path,
    out_folder: Path,
    *,
    existed: bool,
    initial_existing_names: set[str],
    owned_old_files: set[str],
    unowned_existing: set[str],
) -> None:
    """Commit a fully verified staged FITQ 2.0 directory to ``out_folder`` with rollback."""
    staged_names = {p.name for p in stage_dir.iterdir()}
    collisions = unowned_existing & staged_names
    if collisions:
        raise FitqFormatError(
            f"{out_folder}: refusing to overwrite unowned file(s) not listed in existing manifest: "
            f"{sorted(collisions)}"
        )

    if not existed:
        if out_folder.exists():
            raise FitqFormatError(
                f"{out_folder}: output path appeared concurrently during staging; aborting commit"
            )
        stage_dir.rename(out_folder)
        return

    if not out_folder.is_dir():
        raise FitqFormatError(f"{out_folder}: output directory changed during staging; aborting commit")
    current_entries = list(out_folder.iterdir())
    current_names = {p.name for p in current_entries}
    if current_names != initial_existing_names:
        added = sorted(current_names - initial_existing_names)
        removed = sorted(initial_existing_names - current_names)
        raise FitqFormatError(
            f"{out_folder}: output directory contents changed during staging "
            f"(added={added}, removed={removed}); aborting commit to preserve user files"
        )
    # Never treat a real subdirectory as a manifest-owned file:
    owned_dirs = [
        p.name for p in current_entries
        if p.name in owned_old_files and p.is_dir() and not p.is_symlink()
    ]
    if owned_dirs:
        raise FitqFormatError(
            f"{out_folder}: refusing to delete directory colliding with manifest-owned file name(s): {sorted(owned_dirs)}"
        )

    backup_dir = out_folder.parent / f".{out_folder.name}.backup.{os.getpid()}"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)

    if not unowned_existing:
        out_folder.rename(backup_dir)
        try:
            stage_dir.rename(out_folder)
        except Exception:
            if not out_folder.exists() and backup_dir.exists():
                backup_dir.rename(out_folder)
            raise
        shutil.rmtree(backup_dir, ignore_errors=True)
        return

    # Unowned non-colliding files live alongside the old checkpoint: replace only manifest-owned files.
    backup_dir.mkdir(parents=False, exist_ok=False)
    moved_old: list[str] = []
    moved_new: list[str] = []
    try:
        for name in sorted(owned_old_files):
            src = out_folder / name
            if (src.is_file() or src.is_symlink()):
                src.rename(backup_dir / name)
                moved_old.append(name)
        for name in sorted(staged_names):
            (stage_dir / name).rename(out_folder / name)
            moved_new.append(name)
    except Exception:
        for name in reversed(moved_new):
            p = out_folder / name
            if p.exists() or p.is_symlink():
                try:
                    p.unlink()
                except OSError:
                    pass
        for name in reversed(moved_old):
            bp = backup_dir / name
            if bp.exists() or bp.is_symlink():
                bp.rename(out_folder / name)
        shutil.rmtree(backup_dir, ignore_errors=True)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)
    shutil.rmtree(stage_dir, ignore_errors=True)


def _assemble_v2(
    base_manifest: Path,
    engram_manifest: Path,
    args: argparse.Namespace,
    *,
    base_requested_shard: str | None = None,
    engram_requested_shard: str | None = None,
) -> int:
    t0 = time.monotonic()
    if getattr(args, "verify_payloads", False) and getattr(args, "no_verify", False):
        raise FitqFormatError("cannot combine --verify-payloads with --no-verify")

    out_folder = Path(args.out).expanduser().resolve()
    if out_folder.suffix.lower() in (".fitq", ".safetensors", ".json"):
        raise FitqFormatError(
            f"FITQ 2.0 --out must be a model directory path (not a file path): {out_folder}"
        )

    base_folder = base_manifest.parent.resolve()
    eng_folder = engram_manifest.parent.resolve()
    if out_folder in (base_folder, eng_folder):
        raise FitqFormatError("output directory must be different from --base and --engram directories")

    # Crash-safe write guard (FORMAT.md §7): require empty/new dir by default; with --force only replace
    # files strictly owned by a valid existing FITQ 2.0 manifest, never touching unowned user files or FITQ 1.0.
    out_existed = out_folder.exists()
    initial_existing_names: set[str] = set()
    owned_old_files: set[str] = set()
    unowned_existing: set[str] = set()
    if out_existed:
        if not out_folder.is_dir():
            raise FitqFormatError(f"{out_folder} exists and is not a directory")
        existing_entries = list(out_folder.iterdir())
        if any(p.suffix.lower() == ".fitq" for p in existing_entries):
            raise FitqFormatError(
                f"{out_folder} contains FITQ 1.0 checkpoint files; refusing to mix FITQ 1.0 and FITQ 2.0"
            )
        initial_existing_names = {p.name for p in existing_entries}
        if initial_existing_names:
            if not args.force:
                raise FitqFormatError(
                    f"{out_folder} already exists and is not empty (pass --force to overwrite an existing FITQ 2.0 checkpoint)"
                )
            old_man = out_folder / MANIFEST_NAME
            if not old_man.is_file():
                raise FitqFormatError(
                    f"{out_folder}: --force requires an existing FITQ 2.0 {MANIFEST_NAME} to identify owned files"
                )
            old_info = read_fitq_v2_manifest(old_man, allow_trim=True, check_shards=False, check_index=False)
            owned_old_files = {
                MANIFEST_NAME,
                "SHA256SUMS.txt",
                index_name_for_shards_v2(old_info["shards"]),
            } | {sm["file"] for sm in old_info["shards"]}
            if isinstance(old_info["meta"].get("source_files"), dict):
                owned_old_files |= set(old_info["meta"]["source_files"].keys())
            unowned_existing = initial_existing_names - owned_old_files

    print(f"[assemble] Reading FITQ 2.0 base   : {base_folder}")
    base_info = read_fitq_v2_manifest(base_manifest, allow_trim=False, check_shards=True, check_index=True)
    _check_requested_shard_v2(base_info, base_requested_shard)
    print(f"[assemble] Reading FITQ 2.0 engram : {eng_folder}")
    eng_info = read_fitq_v2_manifest(engram_manifest, allow_trim=False, check_shards=True, check_index=True)
    _check_requested_shard_v2(eng_info, engram_requested_shard)

    base_meta = base_info["meta"]
    eng_meta = eng_info["meta"]
    if base_meta.get("partial") is not None:
        raise FitqFormatError(f"base model is partial ({base_meta.get('partial')!r}); expected a complete model")
    if eng_meta.get("partial") is not None:
        raise FitqFormatError(f"engram pack is partial ({eng_meta.get('partial')!r}); expected a complete engram pack")

    base_snapshot = str(base_meta["snapshot"])
    eng_snapshot = str(eng_meta["snapshot"])
    if base_snapshot != eng_snapshot:
        raise FitqFormatError(
            f"FITQ 2.0 snapshot mismatch: base={base_snapshot!r} vs engram={eng_snapshot!r}"
        )
    snapshot = base_snapshot

    bm_src = str(base_meta.get("source_model") or "").strip()
    em_src = str(eng_meta.get("source_model") or "").strip()
    if bm_src and em_src and bm_src != em_src and not args.allow_mismatch:
        raise FitqFormatError(
            f"source_model mismatch: base={bm_src!r} vs engram={em_src!r} (pass --allow-mismatch to override)"
        )

    base_tensors = base_info["tensors"]
    eng_tensors = eng_info["tensors"]
    base_tsha = base_meta["tensor_sha256"]
    eng_tsha = eng_meta["tensor_sha256"]

    # Select table tensors from engram pack, then validate collisions strictly by role and shared signs.
    selected_eng_tables: set[str] = {
        name for name, e in eng_tensors.items() if str(e.get("role", "")) in TABLE_ROLES
    }
    if not selected_eng_tables:
        raise FitqFormatError(f"{eng_folder}: contains no tensors with role in {sorted(TABLE_ROLES)}")

    dropped_base: set[str] = set()
    for tn in sorted(selected_eng_tables):
        if tn in base_tensors:
            base_role = str(base_tensors[tn].get("role", ""))
            if base_role not in TABLE_ROLES:
                raise FitqFormatError(
                    f"refusing to replace non-table base tensor {tn!r} (role={base_role!r})"
                )
            if not args.replace_tables:
                raise FitqFormatError(
                    f"base model already contains table tensor {tn!r} (pass --replace-tables to replace it)"
                )
            dropped_base.add(tn)

    selected_eng_set: set[str] = set(selected_eng_tables)
    eng_sign_refs: set[str] = set()
    for tn in selected_eng_tables:
        si_ref = eng_tensors[tn].get("sign_in")
        if isinstance(si_ref, str) and si_ref in eng_tensors:
            eng_sign_refs.add(si_ref)

    for sn in sorted(eng_sign_refs):
        if sn in base_tensors:
            base_rec_cmp = {k: v for k, v in base_tensors[sn].items() if k != "shard"}
            eng_rec_cmp = {k: v for k, v in eng_tensors[sn].items() if k != "shard"}
            if (
                base_tensors[sn].get("kind") == "signs"
                and eng_tensors[sn].get("kind") == "signs"
                and base_rec_cmp == eng_rec_cmp
                and base_tsha[sn] == eng_tsha[sn]
            ):
                # Identical shared sign tensor already present in base: reuse it without duplicating.
                continue
            kept_refs = [
                k for k, v in sorted(base_tensors.items())
                if k not in dropped_base and (v.get("sign_in") == sn or v.get("sign_out") == sn)
            ]
            if kept_refs or base_tensors[sn].get("kind") != "signs" or not args.replace_tables:
                raise FitqFormatError(
                    f"sign tensor {sn!r} conflicts with existing base tensor"
                    + (f" (referenced by {kept_refs[:3]})" if kept_refs else "")
                )
            dropped_base.add(sn)
            selected_eng_set.add(sn)
        else:
            selected_eng_set.add(sn)
    selected_eng = sorted(selected_eng_set)

    # Plan output shards: untouched shards are zero-copy linked/copied; mixed shards are repacked.
    def _collect_shard_ops(origin: str, info: dict[str, Any], keep_pred: Any) -> list[dict[str, Any]]:
        by_shard: list[list[str]] = [[] for _ in range(len(info["shards"]))]
        for tn in sorted(info["tensors"]):
            by_shard[info["tensors"][tn]["shard"]].append(tn)
        ops: list[dict[str, Any]] = []
        for si, sm in enumerate(info["shards"]):
            all_in_shard = by_shard[si]
            kept = [tn for tn in all_in_shard if keep_pred(tn)]
            if not kept:
                continue
            ops.append(
                {
                    "origin": origin,
                    "src_info": info,
                    "src_shard_meta": sm,
                    "src_path": info["folder"] / sm["file"],
                    "kept_tensors": kept,
                    "whole_shard": len(kept) == len(all_in_shard),
                }
            )
        return ops

    shard_ops = _collect_shard_ops("base", base_info, lambda tn: tn not in dropped_base)
    shard_ops.extend(_collect_shard_ops("engram", eng_info, lambda tn: tn in selected_eng_set))

    if not shard_ops:
        raise FitqFormatError("internal: assembled model has zero shards")

    # Refuse symlink chains where an input shard resolves inside the output directory being replaced:
    if out_existed:
        for op in shard_ops:
            src_real = op["src_path"].resolve()
            if src_real == out_folder or out_folder in src_real.parents:
                raise FitqFormatError(
                    f"refusing to overwrite {out_folder}: input shard {op['src_path']} resolves inside "
                    f"output directory ({src_real}); choose a separate --out directory"
                )

    n_shards = len(shard_ops)
    link_mode = str(getattr(args, "link_mode", "auto"))

    # Verify base source_files exist AND match manifest bytes + SHA-256 before staging or modifying config.json
    base_sf_meta = base_meta.get("source_files") if isinstance(base_meta.get("source_files"), dict) else None
    if base_sf_meta is not None:
        for sf_name, sf_ent in sorted(base_sf_meta.items()):
            sf_p = base_folder / sf_name
            if not sf_p.is_file():
                raise FitqFormatError(f"{base_folder}: missing source_file {sf_name!r} listed in base manifest")
            if sf_p.stat().st_size != int(sf_ent["bytes"]):
                raise FitqFormatError(f"{base_folder}: source_file {sf_name!r} size mismatch vs base manifest")
            got_sf_sha = _file_sha256(sf_p)
            if got_sf_sha != str(sf_ent["sha256"]):
                raise FitqFormatError(
                    f"{base_folder}: source_file {sf_name!r} SHA-256 mismatch vs base manifest "
                    f"({got_sf_sha[:16]} != {str(sf_ent['sha256'])[:16]})"
                )

    # Check disk space for bytes we will actually write (copied shards + kept payload of repacked shards)
    out_folder.parent.mkdir(parents=True, exist_ok=True)
    bytes_to_write = 0
    for op in shard_ops:
        if op["whole_shard"]:
            if link_mode == "copy":
                bytes_to_write += int(op["src_shard_meta"]["bytes"])
        else:
            src_locs = op["src_info"]["part_locs"]
            kept_b = sum(
                int(loc[2]) for tn in op["kept_tensors"] for loc in src_locs[tn].values()
            )
            bytes_to_write += ((kept_b + SHARD_ALIGN_V2 + SHARD_ALIGN_V2 - 1) // SHARD_ALIGN_V2) * SHARD_ALIGN_V2
    if bytes_to_write > 0:
        free_b = shutil.disk_usage(str(out_folder.parent)).free
        if free_b < bytes_to_write + (64 << 20):
            raise FitqFormatError(
                f"insufficient free disk space on {out_folder.parent}: need {_fmt_bytes(bytes_to_write)}, free {_fmt_bytes(free_b)}"
            )

    stage_dir = out_folder.parent / f".{out_folder.name}.stage.{os.getpid()}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=False, exist_ok=False)

    try:
        out_shards_meta: list[dict[str, Any]] = []
        merged_tensors: dict[str, dict[str, Any]] = {}
        merged_tsha: dict[str, str] = {}
        weight_map: dict[str, str] = {}
        total_payload_bytes = 0
        mode_counts: dict[str, int] = {}

        for out_si, op in enumerate(shard_ops):
            out_fname = (
                SAFETENSORS_SINGLE_NAME
                if n_shards == 1
                else f"model-{out_si + 1:05d}-of-{n_shards:05d}{SAFETENSORS_EXT}"
            )
            dst_path = stage_dir / out_fname
            src_sm = op["src_shard_meta"]
            src_info = op["src_info"]

            if op["whole_shard"]:
                eff_mode = _place_shard_file(
                    op["src_path"],
                    dst_path,
                    link_mode,
                    str(src_sm["sha256"]),
                    verify_copy=not args.no_verify,
                )
                mode_counts[eff_mode] = mode_counts.get(eff_mode, 0) + 1
                new_sm: dict[str, Any] = {
                    "file": out_fname,
                    "bytes": int(src_sm["bytes"]),
                    "data_offset": int(src_sm["data_offset"]),
                    "sha256": str(src_sm["sha256"]),
                }
                if "group" in src_sm:
                    new_sm["group"] = src_sm["group"]
                out_shards_meta.append(new_sm)
            else:
                new_sm = _repack_mixed_shard_v2(
                    op["src_path"],
                    dst_path,
                    op["kept_tensors"],
                    src_info["tensors"],
                    src_info["part_locs"],
                    src_info["meta"]["tensor_sha256"],
                    snapshot=snapshot,
                    group=src_sm.get("group"),
                    do_verify=not args.no_verify,
                )
                mode_counts["repacked"] = mode_counts.get("repacked", 0) + 1
                out_shards_meta.append(new_sm)

            src_tensors = src_info["tensors"]
            src_tsha = src_info["meta"]["tensor_sha256"]
            src_locs = src_info["part_locs"]
            for tn in op["kept_tensors"]:
                rec = dict(src_tensors[tn])
                rec["parts"] = dict(rec["parts"])
                rec["shard"] = out_si
                merged_tensors[tn] = rec
                merged_tsha[tn] = str(src_tsha[tn])
                for pn, st_name in rec["parts"].items():
                    if st_name in weight_map:
                        raise FitqFormatError(f"duplicate safetensors key {st_name!r}")
                    weight_map[st_name] = out_fname
                    total_payload_bytes += int(src_locs[tn][pn][2])

        # Explicitly copy all manifest-listed source_files (excluding assembler-generated SHA256SUMS.txt
        # case-insensitively, including dotfiles like .gitattributes), plus any additional plain-name
        # companion files from base_folder that can be tracked cleanly in source_files.
        copied_sidecar_names: set[str] = set()
        extra_copied_names: set[str] = set()
        if base_sf_meta is not None:
            for sf_name in sorted(base_sf_meta):
                if sf_name.lower() == "sha256sums.txt":
                    continue
                shutil.copy2(base_folder / sf_name, stage_dir / sf_name)
                copied_sidecar_names.add(sf_name)

        skip_names_low = {
            MANIFEST_NAME.lower(),
            "sha256sums.txt",
            index_name_for_shards_v2(base_info["shards"]).lower(),
        } | {n.lower() for n in copied_sidecar_names}
        for sm in base_info["shards"]:
            skip_names_low.add(sm["file"].lower())
        for item in sorted(base_folder.iterdir()):
            low = item.name.lower()
            if low in skip_names_low or item.name.startswith(".") or not item.is_file():
                continue
            if (
                low.endswith(SAFETENSORS_EXT)
                or low.endswith(SAFETENSORS_EXT + ".index.json")
                or low.endswith(".fitq")
                or low.endswith(".fitq.shard")
            ):
                continue
            if not _PLAIN_NAME_RE.fullmatch(item.name):
                continue
            shutil.copy2(item, stage_dir / item.name)
            copied_sidecar_names.add(item.name)
            extra_copied_names.add(item.name)
        copied_sidecars = len(copied_sidecar_names)

        # Merge manifest metadata
        merged_meta = dict(base_meta)
        merged_meta["partial"] = None
        merged_meta.pop("trim", None)
        if isinstance(merged_meta.get("source_files"), dict):
            sf_out: dict[str, dict[str, Any]] = {
                k: dict(v) for k, v in merged_meta["source_files"].items() if k.lower() != "sha256sums.txt"
            }
            merged_meta["source_files"] = sf_out
        else:
            sf_out = {}
            if extra_copied_names:
                merged_meta["source_files"] = sf_out
        for name in sorted(extra_copied_names):
            fp = stage_dir / name
            sf_out[name] = {
                "bytes": fp.stat().st_size,
                "sha256": _file_sha256(fp),
            }
        if "required_features" in base_meta or "required_features" in eng_meta:
            rf = sorted(set(base_meta.get("required_features") or []) | set(eng_meta.get("required_features") or []))
            if rf:
                merged_meta["required_features"] = rf

        eng_codes = {str(eng_tensors[n]["code"]) for n in selected_eng if eng_tensors[n].get("code")}
        eng_kinds = {str(eng_tensors[n]["kind"]) for n in selected_eng}
        if len(eng_codes) == 1:
            merged_meta["table"] = next(iter(eng_codes))
        elif len(eng_kinds) == 1:
            merged_meta["table"] = next(iter(eng_kinds))
        if eng_meta.get("table"):
            merged_meta["table"] = eng_meta["table"]

        # Ensure config.json quantization_config matches FITQ 2.0 (updating source_files if modified)
        _sync_config_quantization_config_v2(stage_dir / "config.json", snapshot, merged_meta.get("source_files"))

        # Write model.safetensors.index.json
        idx_name = index_name_for_shards_v2(out_shards_meta)
        idx_bytes = build_safetensors_index_v2(weight_map, total_payload_bytes, snapshot=snapshot)
        (stage_dir / idx_name).write_bytes(idx_bytes)

        # Build and write canonical fitq_manifest.json
        manifest_bytes, manifest_doc = build_manifest_v2(merged_tensors, merged_tsha, out_shards_meta, merged_meta)
        stage_manifest_path = stage_dir / MANIFEST_NAME
        stage_manifest_path.write_bytes(manifest_bytes)

        # Write SHA256SUMS.txt BEFORE final verification so any filename collision is caught pre-commit
        sums_lines: list[str] = [
            f"{hashlib.sha256(manifest_bytes).hexdigest()}  {MANIFEST_NAME}",
            f"{hashlib.sha256(idx_bytes).hexdigest()}  {idx_name}",
        ]
        for sm in out_shards_meta:
            sums_lines.append(f"{sm['sha256']}  {sm['file']}")
        sf_meta = merged_meta.get("source_files") if isinstance(merged_meta.get("source_files"), dict) else {}
        for name in sorted(copied_sidecar_names):
            if name.lower() == "sha256sums.txt":
                continue
            if name in sf_meta and "sha256" in sf_meta[name]:
                sums_lines.append(f"{sf_meta[name]['sha256']}  {name}")
            else:
                sums_lines.append(f"{_file_sha256(stage_dir / name)}  {name}")
        (stage_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

        # Round-trip structural + alignment + index check inside staging dir before touching out_folder
        out_info = read_fitq_v2_manifest(stage_manifest_path, allow_trim=False, check_shards=True, check_index=True)

        # Optional full byte-level payload SHA-256 verification before committing
        if getattr(args, "verify_payloads", False):
            _verify_v2_payloads(out_info, quiet=False)

        # Atomically/reversibly commit staged directory to out_folder
        _commit_staged_v2_dir(
            stage_dir,
            out_folder,
            existed=out_existed,
            initial_existing_names=initial_existing_names,
            owned_old_files=owned_old_files,
            unowned_existing=unowned_existing,
        )
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    dt = max(time.monotonic() - t0, 1e-6)
    total_shard_bytes = sum(int(sm["bytes"]) for sm in out_shards_meta)
    modes_str = ", ".join(f"{k}={v}" for k, v in sorted(mode_counts.items()))
    print(
        f"[assemble] FITQ 2.0 DONE in {_fmt_eta(dt)}: {len(merged_tensors):,} tensors "
        f"({len(merged_tensors) - len(selected_eng):,} base + {len(selected_eng)} engram), "
        f"{n_shards} shard(s) ({_fmt_bytes(total_shard_bytes)}, {modes_str}), "
        f"{copied_sidecars} sidecar(s)"
    )
    print(f"[assemble] weights_sha256={manifest_doc['meta']['weights_sha256']}")
    print(f"[assemble] signature     ={manifest_doc['meta']['signature']}")
    return 0


# =============================================================================
# Unified CLI commands (auto-detect FITQ 1.0 vs FITQ 2.0)
# =============================================================================

def cmd_inspect(args: argparse.Namespace) -> int:
    target_path = Path(args.target)
    ver, target_file, _ = detect_fitq_target(target_path)
    if ver == FORMAT_VERSION_20:
        return _inspect_v2(target_file, requested_shard=_requested_shard_name(target_path))
    return _inspect_v1(target_file)


def cmd_verify(args: argparse.Namespace) -> int:
    target_path = Path(args.target)
    ver, target_file, folder = detect_fitq_target(target_path)
    if ver == FORMAT_VERSION_20:
        return _verify_v2(
            target_file,
            fast=bool(args.fast),
            allow_trim=bool(getattr(args, "allow_trim", False)),
            requested_shard=_requested_shard_name(target_path),
        )
    return _verify_v1(target_file, folder, fast=bool(args.fast))


def cmd_assemble(args: argparse.Namespace) -> int:
    base_path = Path(args.base)
    eng_path = Path(args.engram)
    base_ver, base_target, base_folder = detect_fitq_target(base_path)
    eng_ver, eng_target, _ = detect_fitq_target(eng_path)
    if base_ver != eng_ver:
        raise FitqFormatError(
            f"container version mismatch: --base is FITQ {base_ver}.0 ({base_target}) "
            f"but --engram is FITQ {eng_ver}.0 ({eng_target}); cannot mix FITQ 1.0 and FITQ 2.0"
        )
    if base_ver == FORMAT_VERSION_20:
        return _assemble_v2(
            base_target,
            eng_target,
            args,
            base_requested_shard=_requested_shard_name(base_path),
            engram_requested_shard=_requested_shard_name(eng_path),
        )
    return _assemble_v1(base_target, base_folder, eng_target, args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq_assemble.py",
        description="Zero-dependency FITQ 1.0 & 2.0 Engram / Lookup-Table Assembler & Verifier.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser(
        "assemble",
        help="Merge a --table omit FITQ 1.0 or FITQ 2.0 base model and an Engram pack",
    )
    pa.add_argument("--base", required=True, help="Base model directory (FITQ 1.0/2.0) or model.fitq (--table omit)")
    pa.add_argument("--engram", required=True, help="Standalone Engram pack directory (FITQ 1.0/2.0) or .fitq file")
    pa.add_argument("--out", required=True, help="Output directory (required for FITQ 2.0; recommended for FITQ 1.0)")
    pa.add_argument(
        "--link-mode",
        choices=("auto", "symlink", "hardlink", "copy"),
        default="auto",
        help="FITQ 2.0 shard placement mode (default: auto = zero-copy link with copy fallback)",
    )
    vg = pa.add_mutually_exclusive_group()
    vg.add_argument(
        "--verify-payloads",
        action="store_true",
        help="FITQ 2.0: also run full byte-level shard/tensor SHA-256 verification after zero-copy linking",
    )
    vg.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip per-tensor SHA-256 verification while copying/repacking",
    )
    pa.add_argument("--replace-tables", action="store_true", help="Replace existing table tensors if present in --base")
    pa.add_argument("--allow-mismatch", action="store_true", help="Allow assembling even if meta.source_model differs")
    pa.add_argument("--force", action="store_true", help="Overwrite existing output checkpoint")
    pa.set_defaults(func=cmd_assemble)

    pv = sub.add_parser("verify", help="Verify a FITQ 1.0 or FITQ 2.0 model folder or file (manifest, shards, payloads)")
    pv.add_argument("target", help="Path to model folder, fitq_manifest.json, or .fitq file")
    pv.add_argument("--fast", action="store_true", help="Verify manifest/header/signature/alignment/index only")
    pv.add_argument("--allow-trim", action="store_true", help="FITQ 2.0: allow verifying trimmed (meta.trim) checkpoints")
    pv.set_defaults(func=cmd_verify)

    pi = sub.add_parser("inspect", help="Inspect a FITQ 1.0 or FITQ 2.0 model folder or file")
    pi.add_argument("target", help="Path to model folder, fitq_manifest.json, or .fitq file")
    pi.set_defaults(func=cmd_inspect)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except FitqFormatError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
