"""Screen many configs in one go and write a summary table.

Retrospective studies: a config may record what validated analysis or test
concluded about that layup,

    known_outcome:
      verdict: FAIL                     # PASS or FAIL
      source: "stress report SR-0412"   # free text

and the batch summary then tallies how the screen would have done: failures
caught, failures missed, false alarms.  That tally, on a program's own past
layups, is the evidence for how much analysis time the screen would save.
"""
import csv
import html
import json
import os
import traceback
from pathlib import Path

from .common import (ConfigError, ERROR, EXIT_CODES, FAIL, INVALID_CONFIG, MARGINAL,
                     OUT_OF_ENVELOPE, PASS, check_keys, eprint, load_yaml, worst)

AGREEMENT_LABELS = {
    "caught": "known failure, screen said FAIL",
    "missed": "known failure, screen said PASS",
    "false_alarm": "known good, screen said FAIL",
    "correct_pass": "known good, screen said PASS",
    "flagged": "screen said MARGINAL or OUT_OF_ENVELOPE (sent for review)",
}


def known_outcome(path):
    """(verdict, source) recorded in the config, or (None, '')."""
    raw = load_yaml(path).get("known_outcome")
    if raw is None:
        return None, ""
    if isinstance(raw, str):
        raw = {"verdict": raw}
    check_keys(raw, {"verdict", "source"}, "known_outcome")
    verdict = str(raw.get("verdict", "")).upper()
    if verdict not in (PASS, FAIL):
        raise ConfigError(f"known_outcome.verdict: must be PASS or FAIL, got "
                          f"{raw.get('verdict')!r}")
    return verdict, str(raw.get("source", ""))


def agreement(known, verdict):
    if known is None or verdict in (ERROR, INVALID_CONFIG):
        return ""
    if verdict in (MARGINAL, OUT_OF_ENVELOPE):
        return "flagged"
    if known == FAIL:
        return "caught" if verdict == FAIL else "missed"
    return "correct_pass" if verdict == PASS else "false_alarm"


def collect(paths):
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files += sorted(q for q in p.iterdir() if q.suffix.lower() in (".yaml", ".yml"))
        elif p.exists():
            files.append(p)
        else:
            raise ConfigError(f"batch: no such file or folder: {p}")
    if not files:
        raise ConfigError("batch: no .yaml configs found")
    return files


def _headline(report):
    """One or two key numbers for the summary row."""
    checks = report.get("checks") or {}
    if report.get("kind") == "design_screen":
        bits = []
        for key, label in (("strength", "strength MS"), ("design_strain", "strain MS"),
                           ("buckling", "buckling MS")):
            cases = (checks.get(key) or {}).get("load_cases") or []
            with_ms = [c for c in cases if c.get("margin_of_safety") is not None]
            if with_ms:
                worst_case = min(with_ms, key=lambda c: c["margin_of_safety"])
                which = f" ({worst_case['name']})" if len(cases) > 1 else ""
                bits.append(f"min {label} {worst_case['margin_of_safety']:+.2f}{which}")
        flagged = [r["id"] for r in (checks.get("design_rules") or {}).get("rules", [])
                   if r["status"] in ("fail", "marginal")]
        if flagged:
            bits.append("rules: " + ", ".join(flagged))
        return "; ".join(bits)
    if report.get("kind") == "zone_check":
        t = checks.get("transitions") or {}
        bits = [f"{t.get('count', 0)} boundaries"]
        bits += [f"{t[k]} {k}" for k in ("fail", "marginal") if t.get(k)]
        return ", ".join(bits)
    if report.get("kind") == "drape_preview":
        bits = []
        gap = checks.get("interlayer_gap")
        if gap and gap.get("max_mm") is not None:
            bits.append(f"gap {gap['max_mm']:.2f} mm")
        res = checks.get("static_residual")
        if res and res.get("fraction_of_mean_vertex_load") is not None:
            bits.append(f"residual {res['fraction_of_mean_vertex_load'] * 100:.0f}% of load")
        return "; ".join(bits)
    return ""


def run_batch(paths, out, html_reports=True, render=True, weights=None, html=None,
              loads_file=None, all_panels=False):
    """Screen every config.  With `loads_file`, design screens take their load
    cases from that table: each config uses the rows for the panel named like
    the config, or, with `all_panels`, runs once per panel in the table."""
    from .cli import _folder_name, detect_kind, run_drape, run_screen
    if html is not None:
        html_reports = html
    files = collect(paths)
    out = Path(out)
    panels = [None]
    if all_panels:
        if loads_file is None:
            raise ConfigError("batch: --all-panels needs --loads")
        from .laminate.loads import panels_in
        panels = panels_in(loads_file)
        if not panels:
            raise ConfigError(f"batch: --all-panels needs a panel column in "
                              f"{Path(loads_file).name}")
    rows = []
    for f, panel in ((f, panel) for f in files for panel in panels):
        label = f.stem if panel is None else f"{f.stem}@{panel}"
        row = {"config": f.name, "name": label, "panel": panel or "", "kind": "",
               "verdict": "", "exit_code": "",
               "headline": "", "first_reason": "", "report": "",
               "known_outcome": "", "known_source": "", "agreement": ""}
        try:
            known, source = known_outcome(f)
            row.update(known_outcome=known or "", known_source=source)
            kind = detect_kind(f)
            row["kind"] = kind
            if kind == "screen":
                report = run_screen(f, out, html=html_reports, quiet=True,
                                    loads_file=loads_file, loads_panel=panel,
                                    run_name=None if panel is None else
                                    f"{load_yaml(f).get('name', f.stem)}@{panel}")
            elif kind == "zones":
                if panel not in (None, panels[0]):
                    continue        # a zone check has no load table: run it once
                from .zones import run_zones
                report = run_zones(f, out, html=html_reports, quiet=True)
            else:
                if panel not in (None, panels[0]):
                    continue        # a drape preview has no load table: run it once
                report = run_drape(f, out, weights=weights, render=render,
                                   html=html_reports, quiet=True)
            row.update(name=report["config_name"], verdict=report["verdict"],
                       exit_code=report["exit_code"], headline=_headline(report),
                       first_reason=(report.get("reasons") or [""])[0],
                       report=f"{_folder_name(report['config_name'])}/screening_report.json")
        except ConfigError as err:
            row.update(verdict=INVALID_CONFIG, exit_code=EXIT_CODES[INVALID_CONFIG],
                       first_reason=str(err))
        except Exception as err:
            row.update(verdict=ERROR, exit_code=EXIT_CODES[ERROR],
                       first_reason=f"{type(err).__name__}: {err}")
            if os.environ.get("PLYGATE_DEBUG"):
                traceback.print_exc()
        row["agreement"] = agreement(row["known_outcome"] or None, row["verdict"])
        rows.append(row)
        shown = row["config"] if panel is None else f"{row['config']} @ {panel}"
        print(f"  {row['verdict']:16s} {shown:38s} {row['headline']}")

    overall = worst(r["verdict"] for r in rows)
    counts = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    retro = None
    judged = [r for r in rows if r["agreement"]]
    if judged:
        retro = {"configs_with_known_outcome": len(judged)}
        retro.update({k: sum(r["agreement"] == k for r in judged) for k in AGREEMENT_LABELS})
    out.mkdir(parents=True, exist_ok=True)
    (out / "batch_summary.json").write_text(json.dumps(
        {"overall": overall, "counts": counts, "retrospective": retro, "results": rows},
        indent=2) + "\n", encoding="utf-8")
    with (out / "batch_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    _write_html(out / "batch_summary.html", rows, counts, overall, html_reports, retro)
    print(f"\n{len(rows)} configs: " + ", ".join(f"{n} {v}" for v, n in counts.items()))
    if retro:
        print(f"against {retro['configs_with_known_outcome']} known outcomes: "
              + ", ".join(f"{retro[k]} {k.replace('_', ' ')}" for k in AGREEMENT_LABELS))
    print(f"summary: {out / 'batch_summary.html'} (also .csv and .json)")
    return EXIT_CODES[overall]


def _write_html(path, rows, counts, overall, linked, retro=None):
    from .html_report import CSS, _VERDICT_CLASS
    esc = html.escape
    body = ""
    for r in rows:
        cls = _VERDICT_CLASS.get(r["verdict"], "info")
        name = esc(r["name"])
        if linked and r["report"]:
            folder = r["report"].rsplit("/", 1)[0]
            name = f'<a href="{esc(folder)}/report.html">{name}</a>'
        known = ""
        if retro:
            known = (f"<td>{esc(r['known_outcome'])}"
                     + (f" <span class='note'>({esc(r['known_source'])})</span>"
                        if r["known_source"] else "")
                     + f"</td><td>{esc(r['agreement'].replace('_', ' '))}</td>")
        body += (f"<tr><td>{name}</td><td>{esc(r['kind'])}</td>"
                 f"<td><span class='chip {cls}'>{esc(r['verdict'].replace('_', ' '))}</span></td>"
                 f"{known}<td>{esc(r['headline'])}</td><td>{esc(r['first_reason'])}</td></tr>")
    retro_html, retro_head = "", ""
    if retro:
        retro_head = "<th>Known outcome</th><th>Agreement</th>"
        items = "".join(f"<li><strong>{retro[k]}</strong> {esc(k.replace('_', ' '))}: "
                        f"{esc(label)}</li>" for k, label in AGREEMENT_LABELS.items())
        retro_html = (f"<h2>Against {retro['configs_with_known_outcome']} known outcomes</h2>"
                      f"<div class='card'><ul class='reasons'>{items}</ul></div>")
    summary = " · ".join(f"{n} {esc(v.replace('_', ' '))}" for v, n in counts.items())
    path.write_text(
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>PlyGate batch summary</title><style>{CSS}</style></head><body>"
        f"<div class='wrap'><h1>Batch summary</h1><p class='sub'>{len(rows)} configs · {summary}</p>"
        "<div class='banner'>PlyGate screening reports are never FAA certification "
        "evidence. A PASS means the candidate is worth validated-FEA time, nothing more.</div>"
        f"{retro_html}"
        "<div class='tablewrap'><table><thead><tr><th>Config</th><th>Screen</th><th>Verdict</th>"
        f"{retro_head}<th>Key numbers</th><th>First reason</th></tr></thead><tbody>{body}</tbody></table></div>"
        "</div></body></html>\n", encoding="utf-8")
