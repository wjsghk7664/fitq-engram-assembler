#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FITQ 1.0 Engram / Lookup-Table Assembler (Zero-Dependency, Pure Python).

Merges a compact FITQ 1.0 base model converted with ``--table omit`` (e.g., 2.0/2.5/3.0/3.25/3.5 bpw)
and a standalone FITQ 1.0 Engram / n-gram table pack (e.g., ``engram_4bpw.fitq`` in ``packedrow t4``)
into a single self-contained, spec-compliant FITQ 1.0 ``model.fitq`` container.

- Zero external dependencies (Python 3.9+ stdlib only — no PyTorch, no CUDA, no GPU required).
- Zero re-quantization: streams pre-packed binary payloads directly at disk speed.
- Full cryptographic verification: checks header signature, weights_sha256, and every tensor's
  SHA-256 during a single streaming pass; writes atomically and generates ``model.fitq.sha256``
  and ``SHA256SUMS.txt``.
- Output passes official ``fitq verify`` with zero warnings and zero errors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
from typing import Any

FORMAT_MAGIC = b"FITQ"
FORMAT_VERSION = 1
PREFIX_BYTES = 16
ALIGN = 64
SIG_PATTERN = b'"signature":"'
COPY_CHUNK = 8 * 1024 * 1024  # 8 MiB streaming buffer
ZERO_PAD = b"\x00" * ALIGN
TABLE_ROLES = frozenset({"table", "table_const"})


class FitqFormatError(ValueError):
    """Raised when an input or output file violates the FITQ 1.0 container specification."""


def _align64(n: int) -> int:
    return (n + ALIGN - 1) & ~(ALIGN - 1)


def _padded_header_len(text_len: int) -> int:
    return _align64(PREFIX_BYTES + text_len) - PREFIX_BYTES


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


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
    s = int(round(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def resolve_fitq_file(path: Path) -> tuple[Path, Path | None]:
    """Return ``(fitq_file, folder_or_none)`` from a file or model directory path."""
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


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise FitqFormatError(f"duplicate JSON key in header: {k!r}")
        out[k] = v
    return out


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


def _object_members(t: bytes, i: int) -> dict[str, bytes]:
    i = _skip_ws(t, i)
    if t[i : i + 1] != b"{":
        raise FitqFormatError("header: expected JSON object")
    i = _skip_ws(t, i + 1)
    out: dict[str, bytes] = {}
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
        out[key] = t[vs:ve]
        i = _skip_ws(t, ve)
        if t[i : i + 1] == b",":
            i += 1
            continue
        if t[i : i + 1] == b"}":
            return out
        raise FitqFormatError("header: expected ',' or '}'")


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
    hdr = json.loads(raw_text.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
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

    # Validate layout & exact file size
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


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(COPY_CHUNK)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def cmd_inspect(args: argparse.Namespace) -> int:
    fitq_path, _ = resolve_fitq_file(Path(args.target))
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


def cmd_verify(args: argparse.Namespace) -> int:
    fitq_path, folder = resolve_fitq_file(Path(args.target))
    t0 = time.monotonic()
    H, hdr, _, file_size = read_fitq_header(fitq_path)
    meta = hdr["meta"]
    tensors = hdr["tensors"]
    tsha_map = meta.get("tensor_sha256") or {}
    print(f"[verify] Header + signature + weights_sha256 OK ({len(tensors):,} tensors, {_fmt_bytes(file_size)})")

    if not args.fast:
        data_base = PREFIX_BYTES + H
        total_payload = file_size - data_base
        done = 0
        last_print = t0
        file_h = hashlib.sha256()
        with open(fitq_path, "rb") as f:
            # Hash prefix + header first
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
                        if any(gap):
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
                    raise FitqFormatError(f"{fitq_path}: tensor {tname!r} SHA-256 mismatch ({got_sha[:16]} != {str(want_sha)[:16]})")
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
            if not args.fast and _file_sha256(sf) != str(info["sha256"]):
                raise FitqFormatError(f"source_file {fname!r} sha256 mismatch")
        print(f"[verify] Folder source_files ({len(meta['source_files'])}) OK")

    print("[verify] PASS")
    return 0


def cmd_assemble(args: argparse.Namespace) -> int:
    base_fitq, base_folder = resolve_fitq_file(Path(args.base))
    engram_fitq, _ = resolve_fitq_file(Path(args.engram))
    out_arg = Path(args.out).expanduser().resolve()

    if out_arg.suffix.lower() == ".fitq":
        out_fitq = out_arg
        out_folder = out_arg.parent
        copy_sidecars = False
    else:
        out_folder = out_arg
        out_fitq = out_folder / "model.fitq"
        copy_sidecars = base_folder is not None

    if out_fitq.exists() and not args.force:
        raise FitqFormatError(f"{out_fitq} already exists (pass --force to overwrite)")
    if out_fitq in (base_fitq, engram_fitq):
        raise FitqFormatError("output path must be different from --base and --engram inputs")

    print(f"[assemble] Reading base   : {base_fitq}")
    base_H, base_hdr, _, base_size = read_fitq_header(base_fitq)
    print(f"[assemble] Reading engram : {engram_fitq}")
    eng_H, eng_hdr, _, eng_size = read_fitq_header(engram_fitq)

    base_meta = base_hdr["meta"]
    eng_meta = eng_hdr["meta"]
    if base_meta.get("partial") is not None:
        raise FitqFormatError(f"base model is partial ({base_meta.get('partial')!r}); expected a complete model")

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

    # Pick table tensors from engram pack
    selected_eng: list[str] = [
        name for name, e in sorted(eng_tensors.items()) if str(e.get("role", "")) in TABLE_ROLES
    ]
    if not selected_eng:
        raise FitqFormatError(f"{engram_fitq}: contains no tensors with role in {sorted(TABLE_ROLES)}")

    # Build merged tensor inventory
    merged_entries: dict[str, dict[str, Any]] = {}
    merged_sizes: dict[str, dict[str, int]] = {}
    merged_hashes: dict[str, str] = {}
    # Source mapping: (source_tag, abs_start_offset, nbytes)
    part_sources: dict[str, dict[str, tuple[str, int, int]]] = {}

    base_data_base = PREFIX_BYTES + base_H
    eng_data_base = PREFIX_BYTES + eng_H

    eng_set = set(selected_eng)
    for name, e in sorted(base_tensors.items()):
        if name in eng_set:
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

    # Check free disk space upfront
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

            out_data_base = PREFIX_BYTES + out_H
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

    # Verify newly written header round-trip cleanly
    read_fitq_header(out_fitq)

    file_sha = file_h.hexdigest()
    sha_sidecar = out_fitq.parent / f"{out_fitq.name}.sha256"
    sha_sidecar.write_text(f"{file_sha}  {out_fitq.name}\n", encoding="utf-8")

    # Copy sidecar files if --base and --out are model directories
    if copy_sidecars and base_folder is not None:
        copied = 0
        skip = {base_fitq.name, f"{base_fitq.name}.sha256", "SHA256SUMS.txt"}
        for item in sorted(base_folder.iterdir()):
            if item.name in skip or item.name.startswith(".") or not item.is_file():
                continue
            dst = out_folder / item.name
            shutil.copy2(item, dst)
            copied += 1
        # Write SHA256SUMS.txt covering model.fitq + sidecars
        sums_lines = [f"{file_sha}  {out_fitq.name}"]
        for item in sorted(out_folder.iterdir()):
            if item.name in (out_fitq.name, sha_sidecar.name, "SHA256SUMS.txt") or item.name.startswith("."):
                continue
            if item.is_file():
                sums_lines.append(f"{_file_sha256(item)}  {item.name}")
        (out_folder / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
        print(f"[assemble] Copied {copied} model sidecar file(s) & wrote SHA256SUMS.txt")

    print(f"[assemble] DONE! {out_fitq.name} sha256={file_sha}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq_assemble.py",
        description="Zero-dependency FITQ 1.0 Engram / Lookup-Table Assembler & Verifier.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("assemble", help="Merge a --table omit FITQ 1.0 base model and an Engram .fitq pack")
    pa.add_argument("--base", required=True, help="Base model directory or model.fitq (--table omit)")
    pa.add_argument("--engram", required=True, help="Standalone Engram .fitq pack or directory")
    pa.add_argument("--out", required=True, help="Output directory (recommended) or output .fitq file path")
    pa.add_argument("--no-verify", action="store_true", help="Skip per-tensor SHA-256 verification while streaming")
    pa.add_argument("--replace-tables", action="store_true", help="Replace existing table tensors if present in --base")
    pa.add_argument("--allow-mismatch", action="store_true", help="Allow assembling even if meta.source_model differs")
    pa.add_argument("--force", action="store_true", help="Overwrite existing output file")
    pa.set_defaults(func=cmd_assemble)

    pv = sub.add_parser("verify", help="Verify a FITQ 1.0 file or model folder (header, signature, payloads)")
    pv.add_argument("target", help="Path to model folder or .fitq file")
    pv.add_argument("--fast", action="store_true", help="Verify header/signature/layout only (skip payload SHA-256)")
    pv.set_defaults(func=cmd_verify)

    pi = sub.add_parser("inspect", help="Inspect a FITQ 1.0 file or model folder")
    pi.add_argument("target", help="Path to model folder or .fitq file")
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
