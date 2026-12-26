#!/usr/bin/env python3
"""07: Comprehensive Scoped, Idempotent, Assertion-Guarded Paper Data Backfill Script.

Programmatically backfills ALL verified experimental results from experiments/results/
into rht_pidq_manuscript.tex, strictly scoped to each \\label{tab:...} or \\label{fig:...}
block with format guardrails and tab:vlSI_benchmark_table immutability verification:

1. results/theory/theorem1_mc.json              -> fig:math_variance_verification
2. results/gemm/gemm_nmse_d1024.json            -> tab:accelerator_pareto_table (NMSE col)
3. results/rtl/yosys_synth_summary.json         -> tab:yosys_rtl_table
4. results/vision/{vit_b16,resnet50}_imagenet.json
   + results/llm/{qwen25_1_5b,tinyllama_1_1b}_wikitext2.json -> tab:application_accuracy_table
5. results/faults/{voltage_droop_behavioral,ber_sweep}.json  -> tab:voltage_scaling_resilience
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any


def _save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _fmt_sci_pgf(val: float) -> str:
    return f"{val:.2e}"


def _fmt_sci_tex(val: float, bold: bool = False) -> str:
    s = f"{val:.2e}"
    mant, exp = s.split("e")
    exp_i = int(exp)
    if bold:
        return f"\\textbf{{{mant}}} $\\bm{{\\times 10^{{{exp_i}}}}}$"
    return f"${mant} \\times 10^{{{exp_i}}}$"


def _fmt_ppl(val: float, bold: bool = False) -> str:
    if val >= 1.0e6:
        exp_i = int(f"{val:.1e}".split("e")[1])
        mant = val / (10**exp_i)
        s = f"> {mant:.1f} \\times 10^{exp_i}"
        return f"$\\bm{{{s}}}$" if bold else f"${s}$"
    if val >= 1.0e5:
        s = f"{val:.2e}"
        mant, exp = s.split("e")
        exp_i = int(exp)
        return f"\\textbf{{{mant}}} $\\bm{{\\times 10^{exp_i}}}$" if bold else f"${mant} \\times 10^{exp_i}$"
    if val >= 1000.0:
        formatted = f"{val:,.2f}".replace(",", r"\,")
        return f"\\textbf{{{formatted}}}" if bold else f"${formatted}$"
    return f"\\textbf{{{val:.2f}}}" if bold else f"${val:.2f}$"


def _fmt_acc(mean: float, std: float, bold: bool = False, show_std: bool = True) -> str:
    if not show_std:
        return f"\\textbf{{{mean:.2f}}}" if bold else f"${mean:.2f}$"
    if bold:
        return f"\\textbf{{{mean:.2f}}} $\\bm{{\\pm}}$ \\textbf{{{std:.2f}}}"
    return f"${mean:.2f} \\pm {std:.2f}$"


def _locate_table_block(tex: str, label: str) -> tuple[int, int, str]:
    """Return (start, end, block_text) for the exact table/table* containing \\label{label}."""
    env_pat = re.compile(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", re.DOTALL)
    target_tag = f"\\label{{{label}}}"
    matches = [m for m in env_pat.finditer(tex) if target_tag in m.group(0)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 table block with {target_tag}, found {len(matches)}.")
    m = matches[0]
    return m.start(), m.end(), m.group(0)


def _assert_valid_nmse_cell(cell: str, context: str) -> None:
    low = cell.lower()
    if "nm" in low or "ghz" in low or "baseline" in low:
        raise AssertionError(f"Refusing to overwrite non-NMSE cell '{cell}' at {context}!")
    if not re.search(r"(\\times\s*10|[0-9]+\.[0-9]+)", cell):
        raise AssertionError(f"Cell '{cell}' at {context} does not look like an NMSE value!")


def _replace_pgf_coords(
    tex: str,
    comment_marker: str,
    new_points: list[tuple[int, float]],
    manifest: list[dict[str, Any]],
    source_file: str,
) -> str:
    pattern = re.compile(
        r"(" + re.escape(comment_marker) + r".*?coordinates\s*\{\s*\n)(.*?)(\n\s*\};)",
        re.DOTALL,
    )
    m = pattern.search(tex)
    if not m:
        return tex
    old_block = m.group(2).strip()
    new_lines = [f"    ({x}, {_fmt_sci_pgf(y)})" for x, y in new_points]
    new_block = "\n".join(new_lines)
    manifest.append(
        {
            "target": f"PGFPlots block: {comment_marker}",
            "old_value": old_block,
            "new_value": new_block,
            "source_file": source_file,
        }
    )
    return tex[: m.start(2)] + new_block + tex[m.end(2) :]


def backfill_theorem1_figure(tex: str, results_dir: Path, manifest: list[dict[str, Any]]) -> str:
    thm_file = results_dir / "theory" / "theorem1_mc.json"
    if not thm_file.exists():
        return tex
    data = json.loads(thm_file.read_text(encoding="utf-8"))
    pts = {(int(r["d"]), int(r["bit_bits"])): float(r["empirical_norm_var_cond"]) for r in data["points"]}

    for b in (2, 3, 4):
        coords = [(d, pts[(d, b)]) for d in (64, 128, 256, 512, 1024, 2048, 4096) if (d, b) in pts]
        if coords:
            tex = _replace_pgf_coords(
                tex, f"% ---------------- b = {b} bits ----------------", coords, manifest, str(thm_file)
            )

    for d in (128, 512, 2048):
        coords = [(b, pts[(d, b)]) for b in (2, 3, 4, 5, 6, 8) if (d, b) in pts]
        if coords:
            tex = _replace_pgf_coords(
                tex, f"% ---------------- d = {d} ----------------", coords, manifest, str(thm_file)
            )

    max_err = data.get("max_relative_error_pct")
    if max_err is not None:
        m = re.search(r"with relative error \$<([0-9.]+)\\%\$", tex)
        if m:
            old_s = m.group(0)
            new_s = f"with relative error $<{max_err + 0.1:.1f}\\%$"
            tex = tex.replace(old_s, new_s, 1)
            manifest.append(
                {
                    "target": "fig:math_variance_verification caption max_rel_err",
                    "old_value": old_s,
                    "new_value": new_s,
                    "source_file": str(thm_file),
                }
            )
    return tex


def backfill_gemm_nmse(tex: str, results_dir: Path, manifest: list[dict[str, Any]]) -> str:
    gemm_file = results_dir / "gemm" / "gemm_nmse_d1024.json"
    if not gemm_file.exists():
        return tex

    data = json.loads(gemm_file.read_text(encoding="utf-8"))
    lookup = {(int(r["bit_bits"]), r["scheme"]): float(r["nmse_mean"]) for r in data["results"]}

    t_start, t_end, block = _locate_table_block(tex, "tab:accelerator_pareto_table")
    body_end = block.find(r"\bottomrule")
    body, tail = block[:body_end], block[body_end:]
    sections = body.split(r"\midrule")
    updated_sections: list[str] = []

    for idx, sec in enumerate(sections):
        if idx == 0:
            updated_sections.append(sec)
            continue
        m_bit = re.search(r"\$b_\{\\mathrm\{bits\}\}\s*=\s*([234])\$", sec)
        if not m_bit:
            updated_sections.append(sec)
            continue
        b = int(m_bit.group(1))
        row_specs = [
            ("det_int", f"Baseline 1 (Det-INT{b})", False),
            ("full_prng", f"Baseline 2 (Full-PRNG INT{b})", False),
            ("drive2", f"Baseline 3 (DRIVE-2 INT{b})", False),
            ("rht_pidq", r"\textbf{Proposed (RHT-PIDQ)}", True),
        ]
        for scheme, label, is_bold in row_specs:
            if (b, scheme) not in lookup:
                continue
            pat = re.compile(r"(" + re.escape(label) + r"\s*&\s*)([^&]+?)(\s*&)")
            m = pat.search(sec)
            if not m:
                raise ValueError(f"Missing row '{label}' in b={b} of tab:accelerator_pareto_table.")
            old_cell = m.group(2).strip()
            _assert_valid_nmse_cell(old_cell, f"tab:accelerator_pareto_table b={b} {scheme}")
            new_cell = _fmt_sci_tex(lookup[(b, scheme)], bold=is_bold)
            manifest.append(
                {
                    "target": f"tab:accelerator_pareto_table NMSE b={b} {scheme}",
                    "old_value": old_cell,
                    "new_value": new_cell,
                    "source_file": str(gemm_file),
                }
            )
            sec = sec[: m.start(2)] + new_cell + sec[m.end(2) :]
        updated_sections.append(sec)

    return tex[:t_start] + r"\midrule".join(updated_sections) + tail + tex[t_end:]


def backfill_yosys_rtl_table(tex: str, results_dir: Path, manifest: list[dict[str, Any]]) -> str:
    rtl_file = results_dir / "rtl" / "yosys_synth_summary.json"
    if not rtl_file.exists() or r"\label{tab:yosys_rtl_table}" not in tex:
        return tex

    data = json.loads(rtl_file.read_text(encoding="utf-8"))
    by_scheme = {r["scheme"]: r for r in data["results"]}
    ref_ffs = float(by_scheme["rht_pidq"]["flip_flops"])
    t_start, t_end, block = _locate_table_block(tex, "tab:yosys_rtl_table")

    row_map = [
        ("det_int", r"Baseline 1 (\texttt{baseline\_det\_int})", False),
        ("full_prng", r"Baseline 2 (\texttt{baseline\_full\_prng})", False),
        ("drive2", r"Baseline 3 (\texttt{baseline\_drive2})", False),
        ("rht_pidq", r"\textbf{Proposed (\texttt{rht\_pidq\_encoder})}", True),
    ]
    for sc, label, bold in row_map:
        r = by_scheme[sc]
        cells = int(r["num_cells"])
        ff = int(r["flip_flops"])
        comb = cells - ff
        lanes = int(r.get("lanes", 64))
        cells_raw = f"{cells:,}".replace(",", r"\,")
        comb_raw = f"{comb:,}".replace(",", r"\,")
        ff_raw = f"{ff:,}".replace(",", r"\,")
        cells_s = f"$\\bm{{{cells_raw}}}$" if bold else f"${cells_raw}$"
        comb_s = f"$\\bm{{{comb_raw}}}$" if bold else f"${comb_raw}$"
        kge_s = f"$\\bm{{{r['kge']:.2f}}}$" if bold else f"${r['kge']:.2f}$"
        ff_s = f"$\\bm{{{ff_raw}}}$" if bold else f"${ff_raw}$"
        ffl_s = f"$\\bm{{{ff / lanes:.2f}}}$" if bold else f"${ff / lanes:.2f}$"
        ratio_s = f"$\\bm{{{ff / ref_ffs:.2f}\\times}}$" if bold else f"${ff / ref_ffs:.2f}\\times$"
        pat = re.compile(r"(" + re.escape(label) + r"\s*&\s*)([^\n]+?)(\\\\)")
        m = pat.search(block)
        if not m:
            raise ValueError(f"Missing row '{label}' in tab:yosys_rtl_table")
        old_vals = m.group(2).strip()
        new_vals = f"{cells_s} & {comb_s} & {kge_s} & {ff_s} & {ffl_s} & {ratio_s} "
        manifest.append(
            {
                "target": f"tab:yosys_rtl_table {sc}",
                "old_value": old_vals,
                "new_value": new_vals.strip(),
                "source_file": str(rtl_file),
            }
        )
        block = block[: m.start(2)] + new_vals + block[m.end(2) :]
    return tex[:t_start] + block + tex[t_end:]


def backfill_application_table(tex: str, results_dir: Path, manifest: list[dict[str, Any]]) -> str:
    qwen_f = results_dir / "llm" / "qwen25_1_5b_wikitext2.json"
    tl_f = results_dir / "llm" / "tinyllama_1_1b_wikitext2.json"
    q3b_f = results_dir / "llm" / "qwen25_3b_wikitext2.json"
    vit_f = results_dir / "vision" / "vit_b16_imagenet.json"
    rn_f = results_dir / "vision" / "resnet50_imagenet.json"
    if not all(p.exists() for p in (qwen_f, tl_f, q3b_f, vit_f, rn_f)):
        return tex

    qwen = {(int(r["bit_bits"]), r["scheme"]): r for r in json.loads(qwen_f.read_text())["results"]}
    tl = {(int(r["bit_bits"]), r["scheme"]): r for r in json.loads(tl_f.read_text())["results"]}
    q3b = {(int(r["bit_bits"]), r["scheme"]): r for r in json.loads(q3b_f.read_text())["results"]}
    vit = {(int(r["bit_bits"]), r["scheme"]): r for r in json.loads(vit_f.read_text())["results"]}
    rn_all = json.loads(rn_f.read_text())["results"]
    rn_fp = next(r for r in rn_all if r["scheme"] == "fp16")
    rn_deep = {(int(r["bit_bits"]), r["scheme"]): r for r in rn_all if r.get("scope") == "layer2_to_layer4_d_ge_128"}
    rn_w6 = {r["scheme"]: r for r in rn_all if r.get("scope") == "all_52_conv_bn_folded" and int(r["bit_bits"]) == 6}

    def _fmt_q3b(val: float, bold: bool = False) -> str:
        if not math.isfinite(val):
            return r"$\infty$"
        return _fmt_ppl(val, bold=bold)

    t_start, t_end, block = _locate_table_block(tex, "tab:application_accuracy_table")
    body_end = block.find(r"\bottomrule")
    body, tail = block[:body_end], block[body_end:]
    sections = body.split(r"\midrule")

    src_str = f"{qwen_f}, {tl_f}, {q3b_f}, {vit_f}, {rn_f}"
    # Section 1: FP16/32 Ref
    fp_new = (
        f"{_fmt_ppl(qwen[(16, 'fp16')]['wikitext2_ppl_mean'])} & "
        f"{_fmt_ppl(tl[(16, 'fp16')]['wikitext2_ppl_mean'])} & "
        f"{_fmt_q3b(q3b[(16, 'fp16')]['wikitext2_ppl_mean'])} & "
        f"{_fmt_acc(vit[(16, 'fp16')]['top1_mean'], 0.0, show_std=False)} & "
        f"{_fmt_acc(rn_fp['top1_mean'], 0.0, show_std=False)} & "
        f"{_fmt_acc(rn_fp['top1_mean'], 0.0, show_std=False)} "
    )
    pat_fp = re.compile(r"(Unquantized Baseline\s*&\s*)([^\n]+?)(\\\\)")
    m = pat_fp.search(sections[1])
    if m:
        manifest.append({"target": "tab:application_accuracy_table FP16", "old_value": m.group(2).strip(), "new_value": fp_new.strip(), "source_file": src_str})
        sections[1] = sections[1][: m.start(2)] + fp_new + sections[1][m.end(2) :]

    # Sections: 2=W6A6, 3=W5A5, 4=W4A4, 5=W3A3
    for sec_idx, b in [(2, 6), (3, 5), (4, 4), (5, 3)]:
        row_specs = [
            ("det_int", f"Baseline 1 (Det-INT{b})", False, False),
            ("full_prng", f"Baseline 2 (Full-PRNG INT{b})", False, True),
            ("drive2", f"Baseline 3 (DRIVE-2 INT{b})", False, True),
            ("rht_pidq", r"\textbf{Proposed (RHT-PIDQ)}", True, True),
        ]
        for sc, label, bold, show_std in row_specs:
            if b in (4, 3):
                q_s = _fmt_ppl(qwen[(b, sc)]["wikitext2_ppl_mean"], bold=bold)
                t_s = _fmt_ppl(tl[(b, sc)]["wikitext2_ppl_mean"], bold=bold)
                q3_s = _fmt_q3b(q3b[(b, sc)]["wikitext2_ppl_mean"], bold=bold)
                rd_s = _fmt_acc(rn_deep[(b, sc)]["top1_mean"], rn_deep[(b, sc)]["top1_std"], bold=bold, show_std=show_std)
                rw6_s = "---"
            elif b == 6:
                q_s = t_s = q3_s = rd_s = "---"
                rw6_s = _fmt_acc(rn_w6[sc]["top1_mean"], rn_w6[sc]["top1_std"], bold=bold, show_std=show_std)
            else:  # b == 5
                q_s = t_s = q3_s = rd_s = rw6_s = "---"
            v_s = _fmt_acc(vit[(b, sc)]["top1_mean"], vit[(b, sc)]["top1_std"], bold=bold, show_std=show_std)
            new_row = f"{q_s} & {t_s} & {q3_s} & {v_s} & {rd_s} & {rw6_s} "
            pat = re.compile(r"(" + re.escape(label) + r"\s*&\s*)([^\n]+?)(\\\\)")
            m = pat.search(sections[sec_idx])
            if not m:
                raise ValueError(f"Missing row '{label}' in W{b}A{b} of tab:application_accuracy_table")
            manifest.append({"target": f"tab:application_accuracy_table W{b}A{b} {sc}", "old_value": m.group(2).strip(), "new_value": new_row.strip(), "source_file": src_str})
            sections[sec_idx] = sections[sec_idx][: m.start(2)] + new_row + sections[sec_idx][m.end(2) :]

    return tex[:t_start] + r"\midrule".join(sections) + tail + tex[t_end:]


def backfill_resilience_table(tex: str, results_dir: Path, manifest: list[dict[str, Any]]) -> str:
    vdd_f = results_dir / "faults" / "voltage_droop_behavioral.json"
    ber_f = results_dir / "faults" / "ber_sweep.json"
    if not (vdd_f.exists() and ber_f.exists()):
        return tex

    vdd_rows = json.loads(vdd_f.read_text())["results"]
    ber_rows = json.loads(ber_f.read_text())["results"]
    vdd_map = {(r["scheme"], round(float(r["vdd"]), 2)): float(r["top1_mean"]) for r in vdd_rows}
    ber_map = {(r["scheme"], f"{float(r['ber']):.1e}"): float(r["ppl_mean"]) for r in ber_rows}

    t_start, t_end, block = _locate_table_block(tex, "tab:voltage_scaling_resilience")
    src_str = f"{vdd_f}, {ber_f}"
    row_specs = [
        ("det_int", "Baseline 1 (Det-INT4)", False),
        ("full_prng", "Baseline 2 (Full-PRNG INT4)", False),
        ("drive2", "Baseline 3 (DRIVE-2 INT4)", False),
        ("rht_pidq", r"\textbf{Proposed (RHT-PIDQ)}", True),
    ]
    def _fmt_pct(v: float, bold: bool) -> str:
        return f"$\\bm{{{v:.1f}\\%}}$" if bold else f"${v:.1f}\\%$"

    def _fmt_ber(v: float, bold: bool) -> str:
        if v >= 1000:
            return _fmt_sci_tex(v, bold=bold)
        return f"$\\bm{{{v:.2f}}}$" if bold else f"${v:.2f}$"

    for sc, label, bold in row_specs:
        v90_v = vdd_map[(sc, 0.90)]
        v68_v = vdd_map[(sc, 0.68)]
        ret68 = 100.0 * v68_v / v90_v if v90_v > 0 else 0.0
        cols = [
            _fmt_pct(v90_v, bold),
            _fmt_pct(vdd_map[(sc, 0.72)], bold),
            _fmt_pct(vdd_map[(sc, 0.70)], bold),
            _fmt_pct(v68_v, bold),
            _fmt_pct(ret68, bold),
            _fmt_ber(ber_map[(sc, "0.0e+00")], bold),
            _fmt_ber(ber_map[(sc, "1.0e-05")], bold),
            _fmt_ber(ber_map[(sc, "1.0e-04")], bold),
            _fmt_ber(ber_map[(sc, "5.0e-04")], bold),
            _fmt_ber(ber_map[(sc, "1.0e-03")], bold),
        ]
        new_row = " & ".join(cols) + " "
        pat = re.compile(r"(" + re.escape(label) + r"\s*&\s*)([^\n]+?)(\\\\)")
        m = pat.search(block)
        if not m:
            raise ValueError(f"Missing row '{label}' in tab:voltage_scaling_resilience")
        manifest.append({"target": f"tab:voltage_scaling_resilience {sc}", "old_value": m.group(2).strip(), "new_value": new_row.strip(), "source_file": src_str})
        block = block[: m.start(2)] + new_row + block[m.end(2) :]
    return tex[:t_start] + block + tex[t_end:]


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill all verified experimental metrics into manuscript")
    parser.add_argument("--tex", type=str, default="../rht_pidq_manuscript.tex")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tex_path = Path(args.tex)
    results_dir = Path(args.results_dir)
    tex = tex_path.read_text(encoding="utf-8")

    # Guardrail: commercial TSMC VLSI table must NEVER be accidentally altered
    _, _, vlsi_before = _locate_table_block(tex, "tab:vlSI_benchmark_table")
    assert "& 28-nm &" in vlsi_before and "&  7-nm &" in vlsi_before, "VLSI table process cells corrupted!"

    manifest: list[dict[str, Any]] = []
    tex = backfill_theorem1_figure(tex, results_dir, manifest)
    tex = backfill_gemm_nmse(tex, results_dir, manifest)
    tex = backfill_yosys_rtl_table(tex, results_dir, manifest)
    tex = backfill_application_table(tex, results_dir, manifest)
    tex = backfill_resilience_table(tex, results_dir, manifest)

    _, _, vlsi_after = _locate_table_block(tex, "tab:vlSI_benchmark_table")
    assert vlsi_after == vlsi_before, "Safety violation: tab:vlSI_benchmark_table was modified!"

    _save_json(
        {"dry_run": args.dry_run, "num_updates": len(manifest), "updates": manifest},
        results_dir / "backfill_manifest.json",
    )
    if not args.dry_run:
        tex_path.write_text(tex, encoding="utf-8")
        print(f"Applied {len(manifest)} verified, assertion-guarded updates to {tex_path}")
    else:
        print(f"[DRY RUN] Computed {len(manifest)} verified, assertion-guarded updates for {tex_path}")


if __name__ == "__main__":
    main()
