#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive stdlib unittest suite for fitq_assemble.py (FITQ 1.0 + FITQ 2.0)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import fitq_assemble as fa  # noqa: E402


# =============================================================================
# Synthetic fixture builders (pure stdlib, 100% spec-compliant)
# =============================================================================

NAMES_V2 = {
    "embedding": "model.embed_tokens.weight",
    "experts": "mlp.experts",
    "head": "lm_head.weight",
    "layers": "model.layers.",
}


def _f32_bytes(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _f16_ones_bytes(n: int) -> bytes:
    # IEEE-754 FP16 1.0 == 0x3C00
    return struct.pack(f"<{n}H", *([0x3C00] * n))


def _u32_bytes(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}I", *vals)


def _write_v1_fitq(
    out_dir: Path,
    *,
    filename: str = "model.fitq",
    entries: dict[str, dict],
    payloads: dict[str, dict[str, bytes]],
    source_model: str = "test/DummyModel",
    table_meta: str | None = None,
    companions: dict[str, bytes] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    source_files: dict[str, dict] = {}
    if companions:
        for fn, data in companions.items():
            (out_dir / fn).write_bytes(data)
            source_files[fn] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    part_sizes: dict[str, dict[str, int]] = {}
    tensor_hashes: dict[str, str] = {}
    for tn in sorted(entries):
        part_sizes[tn] = {}
        th = hashlib.sha256()
        for pn in sorted(payloads[tn]):
            b = payloads[tn][pn]
            part_sizes[tn][pn] = len(b)
            th.update(b)
        tensor_hashes[tn] = th.hexdigest()

    meta: dict = {
        "snapshot": "1.0",
        "source_model": source_model,
        "partial": None,
    }
    if table_meta is not None:
        meta["table"] = table_meta
    if source_files:
        meta["source_files"] = source_files

    signed_text, H, total_size, offsets = fa.build_header10(entries, part_sizes, tensor_hashes, meta)
    fitq_path = out_dir / filename
    with open(fitq_path, "wb") as f:
        f.write(fa.FORMAT_MAGIC + struct.pack("<IQ", fa.FORMAT_VERSION, H))
        f.write(signed_text + b" " * (H - len(signed_text)))
        cur = 0
        for tn in sorted(entries):
            for pn in sorted(payloads[tn]):
                want = offsets[tn][pn]
                if want > cur:
                    f.write(b"\x00" * (want - cur))
                    cur = want
                b = payloads[tn][pn]
                f.write(b)
                cur += len(b)
        assert f.tell() == total_size
    return fitq_path


def _write_v2_checkpoint(
    out_dir: Path,
    *,
    shard_bins: list[tuple[str | None, list[str]]],
    entries: dict[str, dict],
    payloads: dict[str, dict[str, bytes]],
    source_model: str = "test/DummyModel",
    snapshot: str = "2.0",
    table_meta: str | None = None,
    partial: dict | None = None,
    trim: dict | None = None,
    companions: dict[str, bytes] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    source_files: dict[str, dict] = {}
    if companions:
        for fn, data in companions.items():
            (out_dir / fn).write_bytes(data)
            source_files[fn] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    n_shards = len(shard_bins)
    shards_meta: list[dict] = []
    out_tensors: dict[str, dict] = {}
    tensor_hashes: dict[str, str] = {}
    weight_map: dict[str, str] = {}
    total_payload = 0

    for si, (grp, tnames) in enumerate(shard_bins):
        fname = (
            fa.SAFETENSORS_SINGLE_NAME
            if n_shards == 1
            else f"model-{si + 1:05d}-of-{n_shards:05d}{fa.SAFETENSORS_EXT}"
        )
        items = []
        for tn in sorted(tnames):
            rec = dict(entries[tn])
            parts_map = {}
            th = hashlib.sha256()
            for pn in sorted(payloads[tn]):
                st_name, st_dt, st_sh, st_nb, force_a = fa.safetensors_part_spec_v2(tn, rec, pn)
                b = payloads[tn][pn]
                assert len(b) == st_nb, f"{tn}.{pn}: {len(b)} != {st_nb}"
                items.append((tn, pn, st_name, st_dt, st_sh, st_nb, force_a))
                parts_map[pn] = st_name
                th.update(b)
                weight_map[st_name] = fname
                total_payload += st_nb
            rec["parts"] = parts_map
            rec["shard"] = si
            out_tensors[tn] = rec
            tensor_hashes[tn] = th.hexdigest()

        lay = fa.build_safetensors_shard_layout_v2(items, snapshot=snapshot, manifest_name=fa.MANIFEST_NAME)
        sp = out_dir / fname
        sh = hashlib.sha256()
        with open(sp, "wb") as f:
            f.write(lay["header_prefix"])
            sh.update(lay["header_prefix"])
            cur = 0
            for ln, pn, rel_off, nb in lay["ordered_parts"]:
                if rel_off > cur:
                    pad = b"\x00" * (rel_off - cur)
                    f.write(pad)
                    sh.update(pad)
                    cur = rel_off
                b = payloads[ln][pn]
                f.write(b)
                sh.update(b)
                cur += nb
            if lay["spad"] > 0:
                spad = b"\x00" * lay["spad"]
                f.write(spad)
                sh.update(spad)
            assert f.tell() == lay["total_bytes"]

        sm = {
            "file": fname,
            "bytes": lay["total_bytes"],
            "data_offset": lay["data_offset"],
            "sha256": sh.hexdigest(),
        }
        if grp is not None:
            sm["group"] = grp
        shards_meta.append(sm)

    meta: dict = {
        "snapshot": snapshot,
        "source_model": source_model,
        "names": dict(NAMES_V2),
        "partial": partial,
        "a8_block_size": 128,
    }
    if trim is not None:
        meta["trim"] = trim
    if table_meta is not None:
        meta["table"] = table_meta
    if source_files:
        meta["source_files"] = source_files

    idx_bytes = fa.build_safetensors_index_v2(weight_map, total_payload, snapshot=snapshot)
    (out_dir / fa.index_name_for_shards_v2(shards_meta)).write_bytes(idx_bytes)

    man_bytes, _ = fa.build_manifest_v2(out_tensors, tensor_hashes, shards_meta, meta)
    man_path = out_dir / fa.MANIFEST_NAME
    man_path.write_bytes(man_bytes)
    return man_path


def _sample_v2_base_parts() -> tuple[dict[str, dict], dict[str, dict[str, bytes]]]:
    unit_fq2 = struct.unpack(">f", bytes.fromhex("3e004030"))[0]
    entries = {
        "L0.in.q": {
            "kind": "signs",
            "layer": 0,
            "role": "signs",
            "shape": [32],
            "n": 32,
            "block": 16,
        },
        "model.layers.0.self_attn.q_proj.weight": {
            "kind": "packed",
            "layer": 0,
            "role": "attn",
            "shape": [16, 32],
            "code": "fq2",
            "effort": "1x",
            "rot_in": 16,
            "rot_out": 1,
            "sign_in": "L0.in.q",
            "tile_order": "input_major",
            "unit": unit_fq2,
        },
        "model.layers.0.self_attn.v_proj.weight": {
            "kind": "plain8",
            "layer": 0,
            "role": "attn",
            "shape": [16, 16],
            "rot_in": 1,
            "rot_out": 1,
            "sign_in": None,
        },
        "model.layers.0.input_layernorm.weight": {
            "kind": "exact",
            "layer": 0,
            "role": "norm",
            "shape": [32],
            "dtype": "BF16",
        },
        "model.embed_tokens.weight": {
            "kind": "exact",
            "layer": -1,
            "role": "embed",
            "shape": [8, 16],
            "dtype": "F16",
        },
    }
    payloads = {
        "L0.in.q": {"bits": _u32_bytes([0xA55AA55A])},
        "model.layers.0.self_attn.q_proj.weight": {
            "streams": _u32_bytes([0x12345678 + i for i in range(2 * 1 * 16)]),
            "s_row": _f32_bytes([0.125 + 0.01 * i for i in range(16)]),
        },
        "model.layers.0.self_attn.v_proj.weight": {
            "u8": bytes([(i * 17) & 0xFF for i in range(16 * 16)]),
            "s_row": _f32_bytes([0.25 + 0.01 * i for i in range(16)]),
        },
        "model.layers.0.input_layernorm.weight": {
            "data": struct.pack("<32H", *([0x3F80] * 32)),
        },
        "model.embed_tokens.weight": {
            "data": _f16_ones_bytes(8 * 16),
        },
    }
    return entries, payloads


def _sample_v2_engram_parts(seed_offset: int = 0) -> tuple[dict[str, dict], dict[str, dict[str, bytes]]]:
    unit_fq4 = struct.unpack(">f", bytes.fromhex("3df62acf"))[0]
    rw_256 = fa.row_words_v2(256, "fq4")  # 32 words/row
    entries = {
        "model.engram.table.weight": {
            "kind": "packedrow",
            "layer": -1,
            "role": "table",
            "shape": [4, 256],
            "code": "fq4",
            "effort": "1x",
            "unit": unit_fq4,
        },
        "model.engram.short_table.weight": {
            "kind": "int8row",
            "layer": -1,
            "role": "table_const",
            "shape": [4, 32],
        },
    }
    payloads = {
        "model.engram.table.weight": {
            "scale": _f16_ones_bytes(4),
            "streams": _u32_bytes([(0x01020304 + seed_offset + i) & 0xFFFFFFFF for i in range(4 * rw_256)]),
        },
        "model.engram.short_table.weight": {
            "scale": _f16_ones_bytes(4),
            "u8": bytes([(128 + seed_offset + i) & 0xFF for i in range(4 * 32)]),
        },
    }
    return entries, payloads


def _make_config_bytes(with_qc: bool = True, snapshot: str = "2.0") -> bytes:
    doc: dict = {"model_type": "dummy_moe", "hidden_size": 32, "num_hidden_layers": 1}
    if with_qc:
        doc["quantization_config"] = fa.quantization_config_v2(snapshot=snapshot)
    return (json.dumps(doc, indent=2) + "\n").encode("utf-8")


# =============================================================================
# Test Suite
# =============================================================================

class TestFitq10Regression(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_v1_assemble_inspect_verify_and_bitflip(self) -> None:
        base_entries = {
            "model.embed_tokens.weight": {"kind": "exact", "layer": -1, "role": "embed", "shape": [4, 16], "dtype": "F16"},
            "model.layers.0.norm.weight": {"kind": "exact", "layer": 0, "role": "norm", "shape": [16], "dtype": "F32"},
        }
        base_payloads = {
            "model.embed_tokens.weight": {"data": _f16_ones_bytes(64)},
            "model.layers.0.norm.weight": {"data": _f32_bytes([1.0] * 16)},
        }
        eng_entries = {
            "model.engram.table": {"kind": "packedrow", "layer": -1, "role": "table", "shape": [2, 256], "code": "t4"},
        }
        eng_payloads = {
            "model.engram.table": {"scale": _f16_ones_bytes(2), "streams": _u32_bytes([0xDEADBEEF] * 64)},
        }

        base_dir = self.root / "v1_base"
        eng_dir = self.root / "v1_engram"
        out_dir = self.root / "v1_out"
        _write_v1_fitq(
            base_dir,
            entries=base_entries,
            payloads=base_payloads,
            companions={"config.json": b'{"model_type":"dummy"}\n', "tokenizer.json": b"{}\n"},
        )
        _write_v1_fitq(eng_dir, filename="engram_4bpw.fitq", entries=eng_entries, payloads=eng_payloads, table_meta="t4")

        self.assertEqual(fa.main(["assemble", "--base", str(base_dir), "--engram", str(eng_dir), "--out", str(out_dir)]), 0)
        self.assertTrue((out_dir / "model.fitq").is_file())
        self.assertTrue((out_dir / "model.fitq.sha256").is_file())
        self.assertTrue((out_dir / "SHA256SUMS.txt").is_file())
        self.assertTrue((out_dir / "config.json").is_file())

        self.assertEqual(fa.main(["inspect", str(out_dir)]), 0)
        self.assertEqual(fa.main(["verify", str(out_dir)]), 0)
        self.assertEqual(fa.main(["verify", str(out_dir), "--fast"]), 0)

        # Flip 1 bit in final payload byte -> full verify MUST fail
        mf = out_dir / "model.fitq"
        data = bytearray(mf.read_bytes())
        data[-1] ^= 0x01
        mf.write_bytes(bytes(data))
        self.assertNotEqual(fa.main(["verify", str(out_dir)]), 0)


class TestFitq20SpecAndAssembler(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_normative_v2_weights_sha256_vector_and_reshard_invariance(self) -> None:
        # Exact normative vector from FORMAT.md §1.2
        unit_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
        tsha = {
            "L0.in.q": "11" * 32,
            "model.layers.0.self_attn.q_proj.weight": "22" * 32,
        }
        single_tensors = {
            "L0.in.q": {
                "block": 16, "kind": "signs", "layer": 0, "n": 16,
                "parts": {"bits": "L0.in.q.signs"}, "role": "signs", "shape": [16], "shard": 0,
            },
            "model.layers.0.self_attn.q_proj.weight": {
                "code": "fq0p5", "effort": "1x", "kind": "packed", "layer": 0,
                "parts": {
                    "s_row": "model.layers.0.self_attn.q_proj.weight.s_row",
                    "streams": "model.layers.0.self_attn.q_proj.weight.streams",
                },
                "role": "attn", "rot_in": 16, "rot_out": 1, "shape": [16, 16], "sign_in": "L0.in.q",
                "tile_order": "input_major", "unit": unit_f32, "shard": 0,
            },
        }
        sharded_tensors = {
            k: dict(v, shard=idx) for idx, (k, v) in enumerate(sorted(single_tensors.items()))
        }
        want = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"
        self.assertEqual(fa.logical_weights_sha256_v2(tsha, single_tensors), want)
        self.assertEqual(fa.logical_weights_sha256_v2(tsha, sharded_tensors), want)

        # Full on-disk single-shard vs multi-shard vs assembled invariance check
        base_e, base_p = _sample_v2_base_parts()
        eng_e, eng_p = _sample_v2_engram_parts()
        all_e = {**base_e, **eng_e}
        all_p = {**base_p, **eng_p}

        d_single = self.root / "inv_single"
        d_multi = self.root / "inv_multi"
        _write_v2_checkpoint(
            d_single,
            shard_bins=[(None, sorted(all_e))],
            entries=all_e,
            payloads=all_p,
            table_meta="fq4",
            companions={"config.json": _make_config_bytes()},
        )
        _write_v2_checkpoint(
            d_multi,
            shard_bins=[
                ("native", ["model.embed_tokens.weight", "model.layers.0.input_layernorm.weight"]),
                ("core", ["L0.in.q", "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.v_proj.weight"]),
                ("tables", sorted(eng_e)),
            ],
            entries=all_e,
            payloads=all_p,
            table_meta="fq4",
            companions={"config.json": _make_config_bytes()},
        )
        m_single = json.loads((d_single / fa.MANIFEST_NAME).read_text(encoding="utf-8"))
        m_multi = json.loads((d_multi / fa.MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertEqual(m_single["meta"]["weights_sha256"], m_multi["meta"]["weights_sha256"])
        self.assertEqual(fa.main(["verify", str(d_single)]), 0)
        self.assertEqual(fa.main(["verify", str(d_multi)]), 0)

    def _build_v2_base_and_engram(self, *, single_shard_inputs: bool = False) -> tuple[Path, Path]:
        base_e, base_p = _sample_v2_base_parts()
        eng_e, eng_p = _sample_v2_engram_parts()
        base_dir = self.root / ("v2_base_1s" if single_shard_inputs else "v2_base")
        eng_dir = self.root / ("v2_eng_1s" if single_shard_inputs else "v2_eng")
        if single_shard_inputs:
            b_bins = [(None, sorted(base_e))]
        else:
            b_bins = [
                ("native", ["model.embed_tokens.weight", "model.layers.0.input_layernorm.weight"]),
                ("core", ["L0.in.q", "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.v_proj.weight"]),
            ]
        _write_v2_checkpoint(
            base_dir,
            shard_bins=b_bins,
            entries=base_e,
            payloads=base_p,
            companions={"config.json": _make_config_bytes(with_qc=False), "tokenizer.json": b'{"version":"1.0"}\n'},
        )
        _write_v2_checkpoint(
            eng_dir,
            shard_bins=[("tables", sorted(eng_e))],
            entries=eng_e,
            payloads=eng_p,
            table_meta="fq4",
            partial=None,
        )
        return base_dir, eng_dir

    def test_v2_assemble_auto_hardlink_copy_and_speed(self) -> None:
        base_dir, eng_dir = self._build_v2_base_and_engram()

        # 1. auto mode
        out_auto = self.root / "out_auto"
        t0 = time.monotonic()
        self.assertEqual(
            fa.main(["assemble", "--base", str(base_dir), "--engram", str(eng_dir), "--out", str(out_auto), "--link-mode", "auto"]),
            0,
        )
        dt = time.monotonic() - t0
        self.assertLess(dt, 1.0, f"zero-copy FITQ 2.0 assembly took {dt:.3f}s (>= 1s)")
        self.assertEqual(fa.main(["inspect", str(out_auto)]), 0)
        self.assertEqual(fa.main(["verify", str(out_auto)]), 0)
        self.assertEqual(fa.main(["verify", str(out_auto), "--fast"]), 0)

        # Verify config.json quantization_config was injected AND source_files kept valid
        cfg = json.loads((out_auto / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["quantization_config"], fa.quantization_config_v2("2.0"))

        # Verify canonical manifest JSON formatting (exact byte equality, no trailing newline)
        raw_man = (out_auto / fa.MANIFEST_NAME).read_bytes()
        man = json.loads(raw_man.decode("ascii"))
        self.assertEqual(fa.canonical_json(man).encode("ascii"), raw_man)
        self.assertEqual(len(man["meta"]["shards"]), 3)
        for sm in man["meta"]["shards"]:
            self.assertEqual(sm["bytes"] % 16384, 0)
            self.assertEqual(sm["data_offset"] % 256, 0)

        # Verify model.safetensors.index.json metadata.total_size & weight_map
        idx = json.loads((out_auto / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.assertEqual(idx["metadata"]["format"], "fitq")
        self.assertEqual(idx["metadata"]["tile_order"], "input_major")
        self.assertEqual(idx["weight_map"]["model.engram.table.weight.streams"], "model-00003-of-00003.safetensors")

        # 2. hardlink mode (verify zero-copy same inode)
        out_hl = self.root / "out_hardlink"
        self.assertEqual(
            fa.main([
                "assemble", "--base", str(base_dir), "--engram", str(eng_dir),
                "--out", str(out_hl), "--link-mode", "hardlink", "--verify-payloads",
            ]),
            0,
        )
        self.assertEqual(
            os.stat(base_dir / "model-00001-of-00002.safetensors").st_ino,
            os.stat(out_hl / "model-00001-of-00003.safetensors").st_ino,
        )
        self.assertEqual(
            os.stat(eng_dir / "model.safetensors").st_ino,
            os.stat(out_hl / "model-00003-of-00003.safetensors").st_ino,
        )
        self.assertEqual(fa.main(["verify", str(out_hl)]), 0)

        # 3. copy mode (verify distinct inode + identical weights_sha256)
        out_cp = self.root / "out_copy"
        self.assertEqual(
            fa.main(["assemble", "--base", str(base_dir), "--engram", str(eng_dir), "--out", str(out_cp), "--link-mode", "copy"]),
            0,
        )
        self.assertNotEqual(
            os.stat(eng_dir / "model.safetensors").st_ino,
            os.stat(out_cp / "model-00003-of-00003.safetensors").st_ino,
        )
        self.assertEqual(fa.main(["verify", str(out_cp)]), 0)
        m_hl = json.loads((out_hl / fa.MANIFEST_NAME).read_text(encoding="utf-8"))
        m_cp = json.loads((out_cp / fa.MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertEqual(m_hl["meta"]["weights_sha256"], m_cp["meta"]["weights_sha256"])

        # 4. Single-shard base + single-shard engram -> 2-shard renumbering
        b1, e1 = self._build_v2_base_and_engram(single_shard_inputs=True)
        out_2s = self.root / "out_2s"
        self.assertEqual(fa.main(["assemble", "--base", str(b1), "--engram", str(e1), "--out", str(out_2s)]), 0)
        self.assertTrue((out_2s / "model-00001-of-00002.safetensors").is_file())
        self.assertTrue((out_2s / "model-00002-of-00002.safetensors").is_file())
        self.assertEqual(fa.main(["verify", str(out_2s)]), 0)
        m_2s = json.loads((out_2s / fa.MANIFEST_NAME).read_text(encoding="utf-8"))
        # Re-sharded weights_sha256 MUST equal the 3-shard version!
        self.assertEqual(m_2s["meta"]["weights_sha256"], m_hl["meta"]["weights_sha256"])

    def test_v2_assemble_symlink_mode(self) -> None:
        base_dir, eng_dir = self._build_v2_base_and_engram()
        out_sym = self.root / "out_symlink"

        # Probe whether OS allows unprivileged symlinks
        probe_src = self.root / "probe_src.tmp"
        probe_dst = self.root / "probe_dst.tmp"
        probe_src.write_bytes(b"ok")
        can_symlink = False
        try:
            os.symlink(str(probe_src), str(probe_dst))
            can_symlink = True
            probe_dst.unlink()
        except OSError:
            can_symlink = False
        finally:
            probe_src.unlink(missing_ok=True)

        if can_symlink:
            self.assertEqual(
                fa.main([
                    "assemble", "--base", str(base_dir), "--engram", str(eng_dir),
                    "--out", str(out_sym), "--link-mode", "symlink",
                ]),
                0,
            )
            self.assertTrue((out_sym / "model-00001-of-00003.safetensors").is_symlink())
            self.assertTrue((out_sym / "model-00003-of-00003.safetensors").is_symlink())
            self.assertEqual(fa.main(["verify", str(out_sym)]), 0)
        else:
            # 1. Explicit --link-mode symlink MUST fail clearly (never silently fall back)
            self.assertNotEqual(
                fa.main([
                    "assemble", "--base", str(base_dir), "--engram", str(eng_dir),
                    "--out", str(out_sym), "--link-mode", "symlink",
                ]),
                0,
            )
            # 2. Mock os.symlink -> os.link to verify the exact symlink branch & call arguments
            calls: list[tuple[str, str]] = []

            def _fake_symlink(src: str, dst: str) -> None:
                calls.append((src, dst))
                os.link(src, dst)

            out_sym_mock = self.root / "out_symlink_mock"
            with mock.patch("os.symlink", side_effect=_fake_symlink):
                self.assertEqual(
                    fa.main([
                        "assemble", "--base", str(base_dir), "--engram", str(eng_dir),
                        "--out", str(out_sym_mock), "--link-mode", "symlink",
                    ]),
                    0,
                )
            self.assertEqual(len(calls), 3)
            self.assertEqual(fa.main(["verify", str(out_sym_mock)]), 0)

    def test_v2_replace_tables_mixed_shard_and_guards(self) -> None:
        base_e, base_p = _sample_v2_base_parts()
        old_eng_e, old_eng_p = _sample_v2_engram_parts(seed_offset=0)
        new_eng_e, new_eng_p = _sample_v2_engram_parts(seed_offset=77)

        # Put old engram tensors in a MIXED shard alongside a base tensor!
        mixed_base = self.root / "mixed_base"
        _write_v2_checkpoint(
            mixed_base,
            shard_bins=[
                ("core", ["L0.in.q", "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.v_proj.weight"]),
                ("mixed", ["model.embed_tokens.weight", "model.layers.0.input_layernorm.weight", *sorted(old_eng_e)]),
            ],
            entries={**base_e, **old_eng_e},
            payloads={**base_p, **old_eng_p},
            table_meta="fq4",
            companions={"config.json": _make_config_bytes()},
        )
        new_eng = self.root / "new_eng"
        _write_v2_checkpoint(
            new_eng,
            shard_bins=[("tables", sorted(new_eng_e))],
            entries=new_eng_e,
            payloads=new_eng_p,
            table_meta="fq4",
        )

        out_rep = self.root / "out_replaced"
        # Refused without --replace-tables
        self.assertNotEqual(
            fa.main(["assemble", "--base", str(mixed_base), "--engram", str(new_eng), "--out", str(out_rep)]),
            0,
        )
        # Succeeds with --replace-tables (repacks mixed shard, zero-copy links untouched shards!)
        self.assertEqual(
            fa.main([
                "assemble", "--base", str(mixed_base), "--engram", str(new_eng),
                "--out", str(out_rep), "--replace-tables",
            ]),
            0,
        )
        self.assertEqual(fa.main(["verify", str(out_rep)]), 0)

        # Refuses overwrite without --force; succeeds with --force
        self.assertNotEqual(
            fa.main([
                "assemble", "--base", str(mixed_base), "--engram", str(new_eng),
                "--out", str(out_rep), "--replace-tables",
            ]),
            0,
        )
        self.assertEqual(
            fa.main([
                "assemble", "--base", str(mixed_base), "--engram", str(new_eng),
                "--out", str(out_rep), "--replace-tables", "--force",
            ]),
            0,
        )
        self.assertEqual(fa.main(["verify", str(out_rep)]), 0)

    def test_v2_negative_corruptions_must_fail(self) -> None:
        base_dir, eng_dir = self._build_v2_base_and_engram()
        out_ok = self.root / "neg_base"
        self.assertEqual(
            fa.main(["assemble", "--base", str(base_dir), "--engram", str(eng_dir), "--out", str(out_ok), "--link-mode", "copy"]),
            0,
        )
        self.assertEqual(fa.main(["verify", str(out_ok)]), 0)

        def _clone(tag: str) -> Path:
            dst = self.root / f"neg_{tag}"
            import shutil
            shutil.copytree(out_ok, dst)
            return dst

        # 1. 1-bit flip inside a tensor payload byte -> verify MUST fail!
        d1 = _clone("payload_bitflip")
        sp1 = d1 / "model-00003-of-00003.safetensors"
        raw = bytearray(sp1.read_bytes())
        _, doff, st_hdr, _ = fa.read_safetensors_header_v2(sp1)
        t_off = doff + st_hdr["model.engram.table.weight.streams"]["data_offsets"][0]
        raw[t_off] ^= 0x01
        sp1.write_bytes(bytes(raw))
        self.assertNotEqual(fa.main(["verify", str(d1)]), 0)

        # 2. 1-bit flip inside __fitq_shard_pad padding byte -> verify MUST fail!
        d2 = _clone("pad_bitflip")
        sp2 = d2 / "model-00003-of-00003.safetensors"
        raw2 = bytearray(sp2.read_bytes())
        raw2[-1] ^= 0x80
        sp2.write_bytes(bytes(raw2))
        self.assertNotEqual(fa.main(["verify", str(d2)]), 0)

        # 3. 1-bit flip in fitq_manifest.json -> verify MUST fail!
        d3 = _clone("manifest_corrupt")
        mp3 = d3 / fa.MANIFEST_NAME
        txt3 = mp3.read_text(encoding="ascii")
        mp3.write_text(txt3.replace('"fq4"', '"fq5"', 1), encoding="ascii")
        self.assertNotEqual(fa.main(["verify", str(d3)]), 0)

        # 4. Misaligned shard size (truncate 1 byte -> breaks 16 KiB invariant) -> verify MUST fail!
        d4 = _clone("misaligned_shard")
        sp4 = d4 / "model-00001-of-00003.safetensors"
        sp4.write_bytes(sp4.read_bytes()[:-1])
        self.assertNotEqual(fa.main(["verify", str(d4)]), 0)

        # 5. Tampered model.safetensors.index.json total_size -> verify MUST fail!
        d5 = _clone("bad_index")
        idx_p = d5 / "model.safetensors.index.json"
        idx_doc = json.loads(idx_p.read_text(encoding="utf-8"))
        idx_doc["metadata"]["total_size"] += 4
        idx_p.write_text(json.dumps(idx_doc, indent=2) + "\n", encoding="utf-8")
        self.assertNotEqual(fa.main(["verify", str(d5)]), 0)

        # 6. Tampered source_file companion (config.json) -> verify MUST fail!
        d6 = _clone("bad_source_file")
        (d6 / "config.json").write_text('{"tampered": true}\n', encoding="utf-8")
        self.assertNotEqual(fa.main(["verify", str(d6)]), 0)

        # 7. Legacy FITQ 1.0 code ("t4") smuggled into FITQ 2.0 manifest -> verify MUST fail!
        d7 = _clone("legacy_code_in_v2")
        m7 = json.loads((d7 / fa.MANIFEST_NAME).read_text(encoding="ascii"))
        m7["tensors"]["model.engram.table.weight"]["code"] = "t4"
        mb7, _ = fa.build_manifest_v2(m7["tensors"], m7["meta"]["tensor_sha256"], m7["meta"]["shards"], m7["meta"])
        (d7 / fa.MANIFEST_NAME).write_bytes(mb7)
        self.assertNotEqual(fa.main(["verify", str(d7)]), 0)

        # 8. Trimmed checkpoint (meta.trim non-null) -> default verify MUST fail, --allow-trim passes!
        d8 = self.root / "neg_trimmed"
        base_e, base_p = _sample_v2_base_parts()
        _write_v2_checkpoint(
            d8,
            shard_bins=[(None, sorted(base_e))],
            entries=base_e,
            payloads=base_p,
            trim={"layers": 1, "of": 32},
        )
        self.assertNotEqual(fa.main(["verify", str(d8)]), 0)
        self.assertEqual(fa.main(["verify", str(d8), "--allow-trim"]), 0)

        # 9. Mixing FITQ 1.0 base and FITQ 2.0 engram -> assemble MUST fail!
        v1_dir = self.root / "v1_mix"
        _write_v1_fitq(
            v1_dir,
            entries={"model.embed.weight": {"kind": "exact", "layer": -1, "role": "embed", "shape": [4], "dtype": "F32"}},
            payloads={"model.embed.weight": {"data": _f32_bytes([1.0, 2.0, 3.0, 4.0])}},
        )
        self.assertNotEqual(
            fa.main(["assemble", "--base", str(v1_dir), "--engram", str(eng_dir), "--out", str(self.root / "mix_out")]),
            0,
        )

    def test_v2_value_checks_and_zero_external_deps(self) -> None:
        # 1. Non-zero unused high sign bit (n=16 -> bits 16..31 MUST be zero) -> verify MUST fail!
        d_sign = self.root / "bad_sign"
        _write_v2_checkpoint(
            d_sign,
            shard_bins=[(None, ["L0.in.bad"])],
            entries={"L0.in.bad": {"kind": "signs", "layer": 0, "role": "signs", "shape": [16], "n": 16, "block": 16}},
            payloads={"L0.in.bad": {"bits": _u32_bytes([0x00010000])}},
        )
        self.assertNotEqual(fa.main(["verify", str(d_sign)]), 0)

        # 2. Non-zero packedrow tail pad bit (fq2p5, d=96 -> ns=24, 24*10=240 bits, wc=8, cpad=16) -> verify MUST fail!
        d_pad = self.root / "bad_tail_pad"
        unit_fq2p5 = struct.unpack(">f", bytes.fromhex("3e05617a"))[0]
        rw = fa.row_words_v2(96, "fq2p5")
        bad_words = [0] * rw
        bad_words[-1] = 0x00000001  # illegal bit inside the 16 low coarse pad bits
        _write_v2_checkpoint(
            d_pad,
            shard_bins=[(None, ["model.engram.tail"])],
            entries={
                "model.engram.tail": {
                    "kind": "packedrow", "layer": -1, "role": "table", "shape": [1, 96],
                    "code": "fq2p5", "effort": "1x", "unit": unit_fq2p5,
                }
            },
            payloads={"model.engram.tail": {"scale": _f16_ones_bytes(1), "streams": _u32_bytes(bad_words)}},
        )
        with self.assertRaisesRegex(fa.FitqFormatError, "non-zero coarse pad bits"):
            fa._verify_v2(d_pad / fa.MANIFEST_NAME, fast=False)

        # 3. Verify fitq_assemble.py uses strictly stdlib imports (Python 3.9+ compatible)
        import ast
        import importlib.util
        import sysconfig

        tree = ast.parse((REPO_ROOT / "fitq_assemble.py").read_text(encoding="utf-8"))
        stdlib_names = getattr(sys, "stdlib_module_names", None)
        stdlib_root = Path(sysconfig.get_paths()["stdlib"]).resolve()

        def _is_stdlib_module(top: str) -> bool:
            if stdlib_names is not None:
                return top in stdlib_names
            if top in sys.builtin_module_names:
                return True
            spec = importlib.util.find_spec(top)
            if spec is None or not spec.origin:
                return False
            if spec.origin in ("built-in", "frozen"):
                return True
            origin_p = Path(spec.origin).resolve()
            return stdlib_root in origin_p.parents and "site-packages" not in origin_p.parts

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertTrue(_is_stdlib_module(top), f"non-stdlib import {top!r} in fitq_assemble.py")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertTrue(_is_stdlib_module(top), f"non-stdlib import {top!r} in fitq_assemble.py")

    def test_v2_review_gate_safety_and_integrity_regressions(self) -> None:
        base_dir, eng_dir = self._build_v2_base_and_engram()

        # 1. P0 #1: non-empty folder refused without --force; --force preserves unowned files & refuses collision
        non_empty = self.root / "non_empty_out"
        non_empty.mkdir()
        (non_empty / "config.json").write_text('{"keep":true}\n', encoding="utf-8")
        self.assertNotEqual(
            fa.main(["assemble", "--base", str(base_dir), "--engram", str(eng_dir), "--out", str(non_empty)]),
            0,
        )
        self.assertEqual((non_empty / "config.json").read_text(encoding="utf-8"), '{"keep":true}\n')

        out_live = self.root / "out_force_safe"
        self.assertEqual(
            fa.main(["assemble", "--base", str(base_dir), "--engram", str(eng_dir), "--out", str(out_live), "--link-mode", "copy"]),
            0,
        )
        # User puts unrelated adapter safetensors + index into out_live -> --force MUST preserve both!
        user_st = out_live / "adapter_model.safetensors"
        user_idx = out_live / "adapter_model.safetensors.index.json"
        user_st.write_bytes(b"USER_ADAPTER_BYTES")
        user_idx.write_text('{"adapter":true}\n', encoding="utf-8")
        self.assertEqual(
            fa.main(["assemble", "--base", str(base_dir), "--engram", str(eng_dir), "--out", str(out_live), "--link-mode", "copy", "--force"]),
            0,
        )
        self.assertEqual(user_st.read_bytes(), b"USER_ADAPTER_BYTES")
        self.assertEqual(user_idx.read_text(encoding="utf-8"), '{"adapter":true}\n')
        self.assertEqual(fa.main(["verify", str(out_live)]), 0)

        # 2. P1 #1: failed --force --link-mode copy mid-stream leaves existing checkpoint completely intact
        bad_eng = self.root / "bad_eng_copy"
        import shutil
        shutil.copytree(eng_dir, bad_eng)
        eng_shard = bad_eng / "model.safetensors"
        bdata = bytearray(eng_shard.read_bytes())
        bdata[-1] ^= 0xFF
        eng_shard.write_bytes(bytes(bdata))
        self.assertNotEqual(
            fa.main(["assemble", "--base", str(base_dir), "--engram", str(bad_eng), "--out", str(out_live), "--link-mode", "copy", "--force"]),
            0,
        )
        self.assertEqual(fa.main(["verify", str(out_live)]), 0)

        # 3. P1 #2: refuse mixing FITQ 1.0 and FITQ 2.0 in same output directory
        v1_out = self.root / "v1_dir"
        v1_out.mkdir()
        (v1_out / "model.fitq").write_bytes(b"FITQ")
        self.assertNotEqual(
            fa.main(["assemble", "--base", str(base_dir), "--engram", str(eng_dir), "--out", str(v1_out), "--force"]),
            0,
        )

        # 4. P1 #3: tampered base source_file (config.json) MUST fail assemble even if quantization_config absent;
        #    and dotfile source_files (e.g. .gitattributes) MUST be copied and verified.
        base_e, base_p = _sample_v2_base_parts()
        base_dot = self.root / "base_with_dot"
        _write_v2_checkpoint(
            base_dot,
            shard_bins=[("all", sorted(base_e))],
            entries=base_e,
            payloads=base_p,
            companions={
                "config.json": _make_config_bytes(with_qc=False),
                ".gitattributes": b"*.safetensors filter=lfs diff=lfs merge=lfs -text\n",
            },
        )
        out_dot = self.root / "out_dot"
        self.assertEqual(
            fa.main(["assemble", "--base", str(base_dot), "--engram", str(eng_dir), "--out", str(out_dot)]),
            0,
        )
        self.assertTrue((out_dot / ".gitattributes").is_file())
        self.assertEqual(fa.main(["verify", str(out_dot)]), 0)

        # Now tamper config.json (same byte length: 32 -> 33) -> assemble MUST refuse!
        cfg_p = base_dot / "config.json"
        cfg_p.write_text(cfg_p.read_text(encoding="utf-8").replace("32", "33", 1), encoding="utf-8")
        self.assertNotEqual(
            fa.main(["assemble", "--base", str(base_dot), "--engram", str(eng_dir), "--out", str(self.root / "out_tampered")]),
            0,
        )

        # 5. P1 #4: --replace-tables refuses replacing non-table base tensor (e.g. embed) or conflicting shared sign
        eng_e, eng_p = _sample_v2_engram_parts()
        eng_bad_role = self.root / "eng_collide_embed"
        bad_e = {"model.embed_tokens.weight": dict(eng_e["model.engram.table.weight"])}
        bad_p = {"model.embed_tokens.weight": eng_p["model.engram.table.weight"]}
        _write_v2_checkpoint(eng_bad_role, shard_bins=[("t", ["model.embed_tokens.weight"])], entries=bad_e, payloads=bad_p, table_meta="fq4")
        self.assertNotEqual(
            fa.main(["assemble", "--base", str(base_dir), "--engram", str(eng_bad_role), "--out", str(self.root / "out_bad_role"), "--replace-tables"]),
            0,
        )

        # 6. P1 #5: partial engram pack refused
        eng_partial = self.root / "eng_partial"
        _write_v2_checkpoint(
            eng_partial,
            shard_bins=[("t", sorted(eng_e))],
            entries={k: dict(v, layer=0) for k, v in eng_e.items()},
            payloads=eng_p,
            table_meta="fq4",
            partial={"layers": [0]},
        )
        self.assertNotEqual(
            fa.main(["assemble", "--base", str(base_dir), "--engram", str(eng_partial), "--out", str(self.root / "out_part")]),
            0,
        )

        # 7. P1 #6 & #7: index float/null total_size, duplicate keys, snapshot mismatch rejected
        idx_bad = self.root / "idx_float_check"
        shutil.copytree(out_live, idx_bad)
        ip = idx_bad / "model.safetensors.index.json"
        doc = json.loads(ip.read_text(encoding="utf-8"))
        doc["metadata"]["total_size"] = float(doc["metadata"]["total_size"]) + 0.25
        ip.write_text(json.dumps(doc), encoding="utf-8")
        self.assertNotEqual(fa.main(["verify", str(idx_bad), "--fast"]), 0)

        doc["metadata"]["total_size"] = None
        ip.write_text(json.dumps(doc), encoding="utf-8")
        self.assertNotEqual(fa.main(["verify", str(idx_bad), "--fast"]), 0)

        eng_dev = self.root / "eng_20dev"
        _write_v2_checkpoint(eng_dev, shard_bins=[("t", sorted(eng_e))], entries=eng_e, payloads=eng_p, table_meta="fq4", snapshot="2.0-dev")
        self.assertNotEqual(
            fa.main(["assemble", "--base", str(base_dir), "--engram", str(eng_dev), "--out", str(self.root / "out_snap_mix")]),
            0,
        )

        # 8. P1 #9: unregistered .safetensors in a valid checkpoint folder fails verify
        self.assertNotEqual(fa.main(["verify", str(user_st), "--fast"]), 0)

        # 9. P1 #10: --verify-payloads + --no-verify rejected by parser
        with self.assertRaises(SystemExit):
            fa.build_parser().parse_args([
                "assemble", "--base", "a", "--engram", "b", "--out", "c", "--verify-payloads", "--no-verify"
            ])

        # 10. R2 regressions: unlisted base README.md re-assembled with --force; SHA256SUMS.txt in base
        #     source_files never causes self-referential verify failure; FITQ 1.0 allowed alongside adapter .safetensors
        base_readme = self.root / "base_unlisted_readme"
        shutil.copytree(base_dir, base_readme)
        (base_readme / "README.md").write_text("# Model Card\n", encoding="utf-8")
        out_readme = self.root / "out_readme"
        self.assertEqual(
            fa.main(["assemble", "--base", str(base_readme), "--engram", str(eng_dir), "--out", str(out_readme)]),
            0,
        )
        self.assertEqual(
            fa.main(["assemble", "--base", str(base_readme), "--engram", str(eng_dir), "--out", str(out_readme), "--force"]),
            0,
        )
        self.assertEqual(fa.main(["verify", str(out_readme)]), 0)

        base_sums = self.root / "base_with_sums"
        _write_v2_checkpoint(
            base_sums,
            shard_bins=[("all", sorted(base_e))],
            entries=base_e,
            payloads=base_p,
            companions={
                "config.json": _make_config_bytes(),
                "SHA256SUMS.txt": b"0" * 64 + b"  dummy.txt\n",
            },
        )
        out_sums = self.root / "out_sums"
        self.assertEqual(
            fa.main(["assemble", "--base", str(base_sums), "--engram", str(eng_dir), "--out", str(out_sums), "--verify-payloads"]),
            0,
        )
        self.assertEqual(fa.main(["verify", str(out_sums)]), 0)
        self.assertNotIn("SHA256SUMS.txt", (out_sums / "SHA256SUMS.txt").read_text(encoding="utf-8"))

        # FITQ 1.0 assemble into dir holding an unrelated adapter .safetensors (no fitq_manifest.json) succeeds
        v1_b = self.root / "v1_b_side"
        v1_e = self.root / "v1_e_side"
        _write_v1_fitq(
            v1_b,
            entries={"w.weight": {"kind": "exact", "layer": 0, "role": "norm", "shape": [16], "dtype": "F32"}},
            payloads={"w.weight": {"data": _f32_bytes([1.0] * 16)}},
        )
        _write_v1_fitq(
            v1_e,
            filename="eng.fitq",
            entries={"t.weight": {"kind": "packedrow", "layer": -1, "role": "table", "shape": [2, 256], "code": "t4"}},
            payloads={"t.weight": {"scale": _f16_ones_bytes(2), "streams": _u32_bytes([0x12345678] * 64)}},
            table_meta="t4",
        )
        v1_alongside = self.root / "v1_alongside_adapter"
        v1_alongside.mkdir()
        (v1_alongside / "adapter_model.safetensors").write_bytes(b"ADAPTER")
        self.assertEqual(
            fa.main(["assemble", "--base", str(v1_b), "--engram", str(v1_e), "--out", str(v1_alongside / "combined.fitq")]),
            0,
        )
        self.assertEqual(fa.main(["verify", str(v1_alongside / "combined.fitq")]), 0)

    def test_v2_r3_safety_and_edge_regressions(self) -> None:
        import shutil

        base_dir, eng_dir = self._build_v2_base_and_engram()

        # R3 #1: _commit_staged_v2_dir aborts if a file appears concurrently in out_folder during staging,
        #        and refuses deleting a directory colliding with a manifest-owned file name.
        out_race = self.root / "r3_race_out"
        out_race.mkdir()
        stage_race = self.root / "r3_race_stage"
        stage_race.mkdir()
        (stage_race / fa.MANIFEST_NAME).write_text("{}", encoding="utf-8")
        # Simulate user adding notes.txt after initial empty-dir scan
        (out_race / "notes.txt").write_text("do not lose\n", encoding="utf-8")
        with self.assertRaisesRegex(fa.FitqFormatError, "changed during staging"):
            fa._commit_staged_v2_dir(
                stage_race,
                out_race,
                existed=True,
                initial_existing_names=set(),
                owned_old_files=set(),
                unowned_existing=set(),
            )
        self.assertEqual((out_race / "notes.txt").read_text(encoding="utf-8"), "do not lose\n")

        out_dir_coll = self.root / "r3_owned_dir_collision"
        out_dir_coll.mkdir()
        (out_dir_coll / "config.json").mkdir()
        with self.assertRaisesRegex(fa.FitqFormatError, "refusing to delete directory"):
            fa._commit_staged_v2_dir(
                stage_race,
                out_dir_coll,
                existed=True,
                initial_existing_names={"config.json"},
                owned_old_files={"config.json"},
                unowned_existing=set(),
            )
        self.assertTrue((out_dir_coll / "config.json").is_dir())

        # R3 #2: Input shard resolving inside out_folder (symlink chain A -> B -> A --force) MUST be refused.
        out_chain = self.root / "r3_chain_a"
        self.assertEqual(
            fa.main(["assemble", "--base", str(base_dir), "--engram", str(eng_dir), "--out", str(out_chain), "--link-mode", "copy"]),
            0,
        )
        # Mock resolve() on base_dir's first shard to point inside out_chain (platform-independent symlink test)
        orig_resolve = Path.resolve
        target_shard = base_dir / "model-00001-of-00002.safetensors"
        aliased_dst = out_chain / "model-00001-of-00003.safetensors"

        def _fake_resolve(self_p: Path, *a, **kw) -> Path:
            if self_p == target_shard:
                return orig_resolve(aliased_dst, *a, **kw)
            return orig_resolve(self_p, *a, **kw)

        with mock.patch.object(Path, "resolve", _fake_resolve):
            self.assertNotEqual(
                fa.main([
                    "assemble", "--base", str(base_dir), "--engram", str(eng_dir),
                    "--out", str(out_chain), "--link-mode", "copy", "--force",
                ]),
                0,
            )
        self.assertEqual(fa.main(["verify", str(out_chain)]), 0)

        # R3 #3: _assemble_v1 pre-check matches actual sidecar copy filter (other.fitq not copied,
        #        SHA256SUMS.txt / .sha256 collisions caught before overwrite without --force).
        v1_b = self.root / "r3_v1_base"
        v1_e = self.root / "r3_v1_eng"
        _write_v1_fitq(
            v1_b,
            entries={"w.weight": {"kind": "exact", "layer": 0, "role": "norm", "shape": [16], "dtype": "F32"}},
            payloads={"w.weight": {"data": _f32_bytes([1.0] * 16)}},
            companions={"config.json": b'{"k":1}\n'},
        )
        (v1_b / "extra_other.fitq").write_bytes(b"NOT_A_SIDECAR")
        _write_v1_fitq(
            v1_e,
            filename="eng.fitq",
            entries={"t.weight": {"kind": "packedrow", "layer": -1, "role": "table", "shape": [2, 256], "code": "t4"}},
            payloads={"t.weight": {"scale": _f16_ones_bytes(2), "streams": _u32_bytes([0x12345678] * 64)}},
            table_meta="t4",
        )
        v1_out = self.root / "r3_v1_out"
        v1_out.mkdir()
        (v1_out / "SHA256SUMS.txt").write_text("existing sums\n", encoding="utf-8")
        # Without --force, existing SHA256SUMS.txt MUST block before overwriting!
        self.assertNotEqual(
            fa.main(["assemble", "--base", str(v1_b), "--engram", str(v1_e), "--out", str(v1_out)]),
            0,
        )
        self.assertEqual((v1_out / "SHA256SUMS.txt").read_text(encoding="utf-8"), "existing sums\n")
        # With --force, succeeds and does NOT copy extra_other.fitq
        self.assertEqual(
            fa.main(["assemble", "--base", str(v1_b), "--engram", str(v1_e), "--out", str(v1_out), "--force"]),
            0,
        )
        self.assertFalse((v1_out / "extra_other.fitq").exists())
        self.assertEqual(fa.main(["verify", str(v1_out)]), 0)

        # R3 #4: detect_fitq_target anchors fitq_manifest.json in its un-dereferenced parent directory
        fake_link_dir = self.root / "r3_manifest_parent"
        fake_link_dir.mkdir()
        man_path = fake_link_dir / fa.MANIFEST_NAME
        man_path.write_text("{}", encoding="utf-8")
        ver, resolved_man, resolved_folder = fa.detect_fitq_target(man_path)
        self.assertEqual(ver, fa.FORMAT_VERSION_20)
        self.assertEqual(resolved_man, fake_link_dir.resolve() / fa.MANIFEST_NAME)
        self.assertEqual(resolved_folder, fake_link_dir.resolve())

        # R3 #5: corrupt or non-dict config.json MUST fail assemble instead of silently passing
        bad_cfg_base = self.root / "r3_bad_cfg_base"
        base_e, base_p = _sample_v2_base_parts()
        _write_v2_checkpoint(
            bad_cfg_base,
            shard_bins=[("all", sorted(base_e))],
            entries=base_e,
            payloads=base_p,
            companions={"config.json": b"{not valid json"},
        )
        self.assertNotEqual(
            fa.main(["assemble", "--base", str(bad_cfg_base), "--engram", str(eng_dir), "--out", str(self.root / "r3_bad_cfg_out")]),
            0,
        )
        list_cfg_base = self.root / "r3_list_cfg_base"
        _write_v2_checkpoint(
            list_cfg_base,
            shard_bins=[("all", sorted(base_e))],
            entries=base_e,
            payloads=base_p,
            companions={"config.json": b"[1, 2, 3]\n"},
        )
        self.assertNotEqual(
            fa.main(["assemble", "--base", str(list_cfg_base), "--engram", str(eng_dir), "--out", str(self.root / "r3_list_cfg_out")]),
            0,
        )

        # R3 #6: lowercase sha256sums.txt in base source_files is stripped from output source_files
        low_sums_base = self.root / "r3_low_sums_base"
        _write_v2_checkpoint(
            low_sums_base,
            shard_bins=[("all", sorted(base_e))],
            entries=base_e,
            payloads=base_p,
            companions={"config.json": _make_config_bytes(), "sha256sums.txt": b"0" * 64 + b"  x\n"},
        )
        out_low_sums = self.root / "r3_out_low_sums"
        self.assertEqual(
            fa.main(["assemble", "--base", str(low_sums_base), "--engram", str(eng_dir), "--out", str(out_low_sums)]),
            0,
        )
        man_ls = json.loads((out_low_sums / fa.MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertNotIn("sha256sums.txt", man_ls["meta"].get("source_files", {}))
        self.assertEqual(fa.main(["verify", str(out_low_sums)]), 0)

        # R3 #7: unlisted extra sidecar with spaces/non-ASCII is skipped so --force re-run never collides
        sp_base = self.root / "r3_spaced_sidecar_base"
        shutil.copytree(base_dir, sp_base)
        (sp_base / "notes with spaces.txt").write_text("local memo\n", encoding="utf-8")
        out_sp = self.root / "r3_out_spaced"
        self.assertEqual(
            fa.main(["assemble", "--base", str(sp_base), "--engram", str(eng_dir), "--out", str(out_sp)]),
            0,
        )
        self.assertFalse((out_sp / "notes with spaces.txt").exists())
        self.assertEqual(
            fa.main(["assemble", "--base", str(sp_base), "--engram", str(eng_dir), "--out", str(out_sp), "--force"]),
            0,
        )
        self.assertEqual(fa.main(["verify", str(out_sp)]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
