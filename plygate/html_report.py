"""Readable one-page HTML version of a screening report (report.html).

Self-contained: styles are inline and the before/after frames are embedded,
so the file can be attached to a ticket or opened offline.
"""
import base64
import html
from pathlib import Path

HTML_FILENAME = "report.html"

_VERDICT_CLASS = {"PASS": "pass", "MARGINAL": "marginal", "FAIL": "fail",
                  "OUT_OF_ENVELOPE": "envelope", "ERROR": "error",
                  "INVALID_CONFIG": "error"}
_STATUS_CLASS = {"pass": "pass", "marginal": "marginal", "fail": "fail",
                 "info": "info", "not_evaluated": "info"}

CSS = """
.note{color:var(--muted,#666);font-size:.9rem;margin:.4rem 0 .8rem}
:root{--ink:#16202b;--muted:#5b6876;--line:#dde3ea;--bg:#f6f8fa;--card:#fff;
--pass:#1a7f4b;--passbg:#e3f4ea;--marg:#8a5a00;--margbg:#fdf0d0;--fail:#b3261e;
--failbg:#fbe4e2;--env:#3f4fb5;--envbg:#e6e9fa;--info:#4a5766;--infobg:#e9edf1}
@media (prefers-color-scheme:dark){:root{--ink:#e6ebf0;--muted:#9aa7b5;--line:#2c3743;
--bg:#11161c;--card:#19212a;--pass:#6fd39b;--passbg:#143524;--marg:#f0c267;
--margbg:#3a2c0c;--fail:#ff9a92;--failbg:#431a17;--env:#aab4ff;--envbg:#1f2550;
--info:#b6c1cd;--infobg:#232d38}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:960px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:30px 0 10px}
.sub{color:var(--muted);margin:0 0 16px}
.chip{display:inline-block;padding:3px 10px;border-radius:999px;font-weight:700;
font-size:12px;letter-spacing:.04em;text-transform:uppercase}
.chip.big{font-size:15px;padding:6px 16px}
.pass{color:var(--pass);background:var(--passbg)}.marginal{color:var(--marg);background:var(--margbg)}
.fail,.error{color:var(--fail);background:var(--failbg)}.envelope{color:var(--env);background:var(--envbg)}
.info{color:var(--info);background:var(--infobg)}
.banner{border:1px solid var(--line);border-left:4px solid var(--marg);background:var(--card);
padding:10px 14px;border-radius:6px;margin:16px 0;color:var(--muted);font-size:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin:10px 0}
ul.reasons{margin:8px 0 0;padding-left:20px}ul.reasons li{margin:4px 0}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.04em}
td.num{font-variant-numeric:tabular-nums;white-space:nowrap}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}
.figs img{width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}
.figs figcaption{color:var(--muted);font-size:13px}figure{margin:0}
code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;font-size:14px}
.kv dt{color:var(--muted)}.kv dd{margin:0;overflow-wrap:anywhere}
footer{color:var(--muted);font-size:13px;margin-top:34px;border-top:1px solid var(--line);padding-top:12px}
.plymap{--a0:#257de0;--a45:#f47230;--a90:#00b894;--aother:#8a949e}
@media (prefers-color-scheme:dark){.plymap{--a0:#338ced;--a45:#e76624;--a90:#00a888;--aother:#7d8894}}
.plymap table{width:auto;border-collapse:separate;border-spacing:2px 2px;font-size:12px}
.plymap th,.plymap td{border:0;padding:0 6px;text-transform:none;letter-spacing:0}
.plymap thead th{color:var(--ink);font-weight:600;text-align:center;padding-bottom:4px}
.plymap td.lab{color:var(--ink);white-space:nowrap;padding-right:10px;font-variant-numeric:tabular-nums}
.plymap td.lab .note{font-size:12px;margin:0}
.plymap td.cell{min-width:54px;height:13px;border-radius:3px;padding:0}
.plymap td.gone{background:transparent;box-shadow:inset 0 0 0 1px var(--line)}
.plymap td.a0{background:var(--a0)}.plymap td.a45{background:var(--a45)}
.plymap td.a90{background:var(--a90)}.plymap td.aother{background:var(--aother)}
.plymap tr:hover td.lab{font-weight:700}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;margin:6px 0 10px;color:var(--ink)}
.legend span.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
"""


def esc(x):
    return html.escape(str(x))


def _chip(status, big=False):
    cls = _STATUS_CLASS.get(str(status).lower(), _VERDICT_CLASS.get(str(status), "info"))
    label = str(status).replace("_", " ")
    return f'<span class="chip {cls}{" big" if big else ""}">{esc(label)}</span>'


def _fmt(x, digits=3):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, float)):
        return f"{x:.{digits}g}" if isinstance(x, float) else str(x)
    return esc(x)


def _table(headers, rows):
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _img(path, caption):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return (f'<figure><img alt="{esc(caption)}" src="data:image/png;base64,{data}">'
            f'<figcaption>{esc(caption)}</figcaption></figure>')


def _screen_sections(r):
    out = []
    lam = r.get("laminate")
    if lam:
        ec = lam["engineering_constants"]
        shares = ", ".join(f"{a}°: {v:g}%" for a, v in lam["percent_by_angle"].items())
        out.append("<h2>Laminate</h2><div class='card'><dl class='kv'>"
                   f"<dt>Stacking sequence</dt><dd class='mono'>[{esc(lam['stacking_sequence'])}]</dd>"
                   f"<dt>Plies / thickness</dt><dd>{lam['ply_count']} plies, {lam['thickness_mm']:g} mm</dd>"
                   + (f"<dt>Sandwich</dt><dd>{esc(lam['sandwich']['core'])} "
                      f"{esc(lam['sandwich']['core_type'])} core, "
                      f"{lam['sandwich']['core_thickness_mm']:g} mm; faces "
                      f"{lam['sandwich']['face_thickness_mm']['bottom']:g} mm (bottom) and "
                      f"{lam['sandwich']['face_thickness_mm']['top']:g} mm (top); the "
                      f"moduli below are for the faces alone</dd>"
                      if lam.get("sandwich") else "") +
                   (f"<dt>Skin</dt><dd>the plies, thickness, shares and moduli here "
                    f"describe the skin; the stiffeners are in the table below</dd>"
                    if lam.get("stiffened") else "") +
                   f"<dt>Share by direction</dt><dd>{esc(shares)}</dd>"
                   f"<dt>Effective moduli</dt><dd>Ex {ec['Ex_gpa']:g} GPa · Ey {ec['Ey_gpa']:g} GPa · "
                   f"Gxy {ec['Gxy_gpa']:g} GPa · νxy {ec['nuxy']:g}</dd>"
                   "</dl></div>")
    stf = (lam or {}).get("stiffened")
    if stf:
        walls = [(esc(w["name"]) + (f" ×{w['count']}" if w.get("count", 1) > 1 else ""),
                  f"<span class='num'>{w['width_mm']:g}</span>",
                  f"<span class='num'>{w['thickness_mm']:.3g}</span>",
                  f"<span class='num'>{w['b_over_t']:g}</span>", esc(w["edges"]))
                 for w in stf["walls"]]
        out.append("<h2>Stiffened panel</h2><div class='card'><dl class='kv'>"
                   f"<dt>Stiffeners</dt><dd>{stf['stiffener_count']} {esc(stf['stiffener'])} "
                   f"stiffeners along x at {stf['pitch_mm']:g} mm pitch</dd>"
                   f"<dt>Panel</dt><dd>{stf['length_mm']:g} mm long (between ribs) × "
                   f"{stf['width_mm']:g} mm wide</dd>"
                   f"<dt>Axial load in the skin</dt><dd>"
                   f"{stf['skin_share_of_axial_load'] * 100:.0f}% of nx; the stiffeners "
                   f"carry the rest</dd>"
                   f"<dt>One stiffener with its skin</dt><dd>EA "
                   f"{stf['axial_stiffness_per_pitch_MN']:.3g} MN · EI "
                   f"{stf['bending_stiffness_per_pitch_N_m2']:.4g} N·m² · neutral axis "
                   f"{stf['neutral_axis_above_skin_midsurface_mm']:.3g} mm above the skin "
                   f"mid-surface</dd>"
                   f"<dt>Mass with stiffeners</dt><dd>"
                   f"{stf['areal_mass_with_stiffeners_kg_m2']:.3g} kg/m²</dd>"
                   "</dl></div>"
                   + _table(["Stiffener wall", "Width, mm", "Thickness, mm",
                             "Width / thickness", "Edges"], walls))
    checks = r.get("checks", {})
    rules = checks.get("design_rules")
    if rules:
        rows = [(esc(x["id"].replace("_", " ")), _chip(x["status"]), esc(x["message"]))
                for x in rules["rules"]]
        out.append("<h2>Layup design rules</h2>" + _table(["Rule", "Result", "Finding"], rows))
    src = (r.get("config") or {}).get("loads_file")
    if src:
        panel = f", panel {esc(src['panel'])}" if src.get("panel") else ""
        out.append(f"<div class='card'><strong>Load cases from a table.</strong> "
                   f"{src['rows_used']} of {src['rows_in_file']} rows of "
                   f"<span class='mono'>{esc(src['file'])}</span>{panel}, in "
                   f"{esc(src['units'])}. <span class='note'>sha256 "
                   f"{esc(src['sha256'])}</span></div>")
    thermal = (r.get("laminate") or {}).get("thermal")
    if thermal:
        cte = thermal["laminate_cte_per_c"]
        text = (f"<p>Laminate thermal expansion: x {cte['x'] * 1e6:.2f}, "
                f"y {cte['y'] * 1e6:.2f} microstrain per °C.</p>")
        rows = []
        for c in thermal.get("residual") or []:
            crit = c.get("residual_critical") or {}
            usage = c.get("residual_strength_usage")
            rows.append((esc(c.get("condition") or ""), f"{c['delta_t_c']:+g} °C",
                         "" if usage is None else f"{usage * 100:.0f}%",
                         (f"ply {crit['ply']} ({crit['angle_deg']:g}°), {esc(crit['mode'])}"
                          if crit else ""),
                         _fmt(c.get("warp_estimate_mm")) if c.get("warp_estimate_mm") else ""))
        if rows:
            text += _table(["Condition", "Temperature change from stress-free",
                            "First-ply strength used by residual stress", "Where",
                            "Warp estimate, mm"], rows)
        out.append("<h2>Temperature</h2>" + (f"<div class='card'>{text}</div>" if not rows
                                              else text))
    st = checks.get("strength")
    if st and st.get("load_cases"):
        rows = []
        for c in _shown(st["load_cases"]):
            crit = c.get("critical") or {}
            where = (f"ply {crit['ply']} ({crit['angle_deg']:g}°, {crit['location']}), "
                     f"{esc(crit['mode'])}" if crit else esc(c.get("note", "")))
            rows.append((_case_name(c), _chip(c["status"]),
                         f"<span class='num'>{_fmt(c.get('strength_ratio'))}</span>",
                         f"<span class='num'>{_fmt(c.get('margin_of_safety'))}</span>",
                         f"<span class='num'>{_fmt(c.get('fiber_margin_of_safety'))}</span>",
                         where))
        out.append(f"<h2>First-ply failure ({esc(st['criterion'].replace('_', '-'))})</h2>"
                   + _table(["Load case", "Result", "Strength ratio", "Margin of safety",
                             "Fiber margin", "Critical ply"], rows)
                   + _more(st["load_cases"])
                   + "<p class='note'>Margin of safety = strength ratio / factor of safety "
                     "− 1, at the first failure of any kind. Fiber margin is the same "
                     "for the first fiber-direction failure. A negative margin with a "
                     "positive fiber margin means matrix cracking is predicted, not "
                     "rupture.</p>")
    ds = checks.get("design_strain")
    if ds:
        rows = [(_case_name(c), _chip(c["status"]), esc(c["governing"]),
                 f"<span class='num'>{_fmt(c.get('applied_microstrain', {}).get(c['governing']))}"
                 f" / {_fmt(c.get('allowable_microstrain', {}).get(c['governing']))}</span>",
                 f"<span class='num'>{_fmt(c.get('margin_of_safety'))}</span>")
                for c in _shown(ds["load_cases"])]
        out.append("<h2>Design strain cutoffs</h2>"
                   + (f"<p class='note'>Cutoffs from the {esc(ds['source'])}.</p>"
                      if ds.get("source") else "")
                   + _table(["Load case", "Result", "Governing", "Applied / cutoff, microstrain",
                             "Margin of safety"], rows)
                   + _more(ds["load_cases"]))
    bk = checks.get("buckling")
    if bk and bk.get("load_cases"):
        rows = [(_case_name(c), _chip(c["status"]),
                 f"<span class='num'>{_fmt(c.get('load_factor'))}</span>",
                 f"<span class='num'>{_fmt(c.get('margin_of_safety'))}</span>",
                 esc(c.get("note", ""))) for c in _shown(bk["load_cases"])]
        shear = any("load_factor_without_core_shear" in c for c in bk["load_cases"])
        headers = ["Load case", "Result", "Buckling load factor", "Margin of safety", "Note"]
        if shear:
            rows = [row[:3] + (f"<span class='num'>"
                               f"{_fmt(c.get('load_factor_without_core_shear'))}</span>",)
                    + row[3:] for row, c in zip(rows, _shown(bk["load_cases"]))]
            headers.insert(3, "Factor if the core did not shear")
        out.append(f"<h2>Panel buckling</h2><p class='note'>"
                   f"{esc(bk.get('edges_description', 'simply supported'))}; "
                   f"span/thickness {bk['span_to_thickness']:g}. "
                   f"{esc(bk.get('method', ''))}.</p>"
                   + _table(headers, rows) + _more(bk["load_cases"]))
    elif bk and bk.get("note"):
        out.append(f"<h2>Panel buckling</h2><div class='card'>{_chip('not_evaluated')} "
                   f"{esc(bk['note'])}</div>")
    sand = checks.get("sandwich")
    if sand and sand.get("load_cases"):
        def cell(mode):
            if mode.get("margin_of_safety") is None:
                return f"<span class='note'>{esc(mode.get('note', '—'))}</span>"
            return (f"{_chip(mode['status'])} <span class='num'>"
                    f"{_fmt(mode['margin_of_safety'])}</span>")
        rows = []
        for c in _shown(sand["load_cases"]):
            m = c["modes"]
            w = m["wrinkling"]
            where = (f"{esc(w['face'])} face, {w['compression_mpa']:.0f} MPa at "
                     f"{w['direction_deg']:g}°, allowable {w['allowable_mpa']:.0f} MPa"
                     if w.get("face") else "")
            rows.append((_case_name(c), _chip(c["status"]), cell(m["wrinkling"]),
                         cell(m["dimpling"]), cell(m["crimping"]), cell(m["core_shear"]),
                         where))
        methods = "".join(f"<li>{esc(v)}</li>" for v in (sand.get("methods") or {}).values())
        out.append("<h2>Sandwich: faces and core</h2><p class='note'>Margins of safety "
                   "by failure mode. Face strength is in the first-ply failure table "
                   "above, and panel buckling above includes the core's shear "
                   "flexibility.</p>"
                   + _table(["Load case", "Result", "Face wrinkling", "Intracell buckling",
                             "Shear crimping", "Core shear", "Wrinkling detail"], rows)
                   + _more(sand["load_cases"])
                   + f"<details><summary>Formulas and sources</summary>"
                     f"<ul class='reasons'>{methods}</ul></details>")
    stiff = checks.get("stiffened")
    if stiff and stiff.get("load_cases"):
        def scell(mode):
            if mode.get("margin_of_safety") is None:
                return f"<span class='note'>{esc(mode.get('note', '—'))}</span>"
            return (f"{_chip(mode['status'])} <span class='num'>"
                    f"{_fmt(mode['margin_of_safety'])}</span>")
        rows = []
        for c in _shown(stiff["load_cases"]):
            m = c["modes"]
            rows.append((_case_name(c), _chip(c["status"]),
                         f"<span class='num'>{c['skin_load_n_mm']:.4g}</span>",
                         f"<span class='num'>{c['stiffener_force_kn']:.4g}</span>",
                         scell(m["stiffener_strength"]), scell(m["stiffener_buckling"]),
                         scell(m["crippling"]), scell(m["column"])))
        detail = ""
        crip = stiff.get("crippling") or {}
        if crip.get("walls"):
            detail += ("<p class='note'>Crippling strength of the stiffener: "
                       f"{crip['fcc_mpa']:.0f} MPa. By wall: "
                       + "; ".join(f"{esc(w['wall'])}, width/thickness {w['b_over_t']:g}, "
                                   f"Fcc/Fcu {w['fcc_over_fcu']:.2f} of "
                                   f"{w['fcu_mpa']:.0f} MPa" for w in crip["walls"])
                       + ".</p>")
        col = stiff.get("column") or {}
        if col:
            crush = col.get("crippling_load_kn")
            detail += ("<p class='note'>Column of one stiffener with its skin, effective "
                       f"length {col['effective_length_mm']:g} mm: Euler load "
                       f"{col['euler_load_kn']:.4g} kN"
                       + (f", crippling load {crush:.4g} kN" if crush else "")
                       + f", critical load {col['critical_load_kn']:.4g} kN "
                         f"({esc(col['formula'])}).</p>")
        methods = "".join(f"<li>{esc(v)}</li>" for v in (stiff.get("methods") or {}).values())
        out.append("<h2>Stiffeners</h2><p class='note'>Margins of safety by failure "
                   "mode. Skin strength with its share of the load is in the first-ply "
                   "failure table above; skin buckling between stiffeners and overall "
                   "panel buckling are both in the panel buckling table.</p>"
                   + _table(["Load case", "Result", "Skin load, N/mm", "Force per stiffener, kN",
                             "Stiffener strength", "Wall buckling", "Crippling", "Column"],
                            rows)
                   + _more(stiff["load_cases"]) + detail
                   + f"<details><summary>Formulas and sources</summary>"
                     f"<ul class='reasons'>{methods}</ul></details>")
    if r.get("not_covered"):
        items = "".join(f"<li>{esc(x)}</li>" for x in r["not_covered"])
        out.append(f"<h2>Not covered by this screen</h2><div class='card'>"
                   f"<ul class='reasons'>{items}</ul></div>")
    return out


MAX_ROWS = 15      # load cases shown per table; the JSON report holds them all


def _shown(cases):
    """The load cases a table shows: all of them, or the lowest margins first."""
    if len(cases) <= MAX_ROWS:
        return cases
    key = lambda c: (c.get("margin_of_safety") is None, c.get("margin_of_safety") or 0.0)
    return sorted(cases, key=key)[:MAX_ROWS]


def _more(cases):
    if len(cases) <= MAX_ROWS:
        return ""
    return (f"<p class='note'>The {MAX_ROWS} lowest margins of {len(cases)} load cases "
            f"are shown. All of them are in <code>screening_report.json</code>.</p>")


def _case_name(c):
    extra = [x for x in (c.get("condition"),
                         f"ΔT {c['delta_t_c']:+g} °C" if c.get("delta_t_c") else None) if x]
    return esc(c["name"]) + (f" <span class='note'>{esc(', '.join(extra))}</span>"
                             if extra else "")


def _angle_class(angle):
    a = abs(float(angle))
    if a < 1e-6:
        return "a0"
    if abs(a - 45.0) < 1e-6:
        return "a45"
    if abs(a - 90.0) < 1e-6:
        return "a90"
    return "aother"


def _ply_map(rows, zones):
    """The plies of every zone side by side, top ply first: a filled cell where
    the ply is in the zone, an outline where it has been dropped."""
    used = {_angle_class(r["angle_deg"]) for r in rows}
    legend = "".join(
        f"<span><span class='sw' style='background:var(--{cls})'></span>{label}</span>"
        for cls, label in (("a0", "0°"), ("a45", "±45°"), ("a90", "90°"),
                           ("aother", "other angles")) if cls in used)
    legend += ("<span><span class='sw' style='box-shadow:inset 0 0 0 1px var(--line)'>"
               "</span>not in this zone</span>")
    head = "<th></th>" + "".join(f"<th>{esc(z)}</th>" for z in zones)
    body = []
    for r in reversed(rows):
        name = f" <span class='note'>{esc(r['label'])}</span>" if r.get("label") else ""
        cells = "".join(
            (f"<td class='cell {_angle_class(r['angle_deg'])}' "
             f"title='{esc(z)}: ply at {r['angle_deg']:g}°'></td>") if r["present"].get(z)
            else f"<td class='cell gone' title='{esc(z)}: not present'></td>" for z in zones)
        body.append(f"<tr><td class='lab'>{r['ply']} · {r['angle_deg']:g}°{name}</td>"
                    f"{cells}</tr>")
    return (f"<div class='plymap'><div class='legend'>{legend}</div><div class='tablewrap'>"
            f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
            f"</div></div>")


def _zone_sections(r):
    out = []
    zones = r.get("zones") or []
    if zones:
        rows = []
        for z in zones:
            found = z.get("layup_rule_findings") or []
            rules = ("none" if not found else
                     ", ".join(esc(f["id"].replace("_", " ")) for f in found))
            rows.append((esc(z["name"]), f"<span class='num'>{z['ply_count']}</span>",
                         "—" if z.get("thickness_mm") is None
                         else f"<span class='num'>{z['thickness_mm']:g}</span>",
                         f"<span class='mono'>{esc(z['stacking_sequence'])}</span>",
                         "yes" if z["symmetric"] else "no", "yes" if z["balanced"] else "no",
                         f"<span class='num'>{z['nuxy']:.3f}</span>", rules))
        out.append("<h2>Zones</h2>"
                   + _table(["Zone", "Plies", "Thickness, mm", "Stacking sequence",
                             "Symmetric", "Balanced", "Poisson's ratio",
                             "Layup rule findings"], rows)
                   + "<p class='note'>Layup rule findings are listed for information; "
                     "screen each zone with <code>plygate screen</code> for its own "
                     "verdict.</p>")
    transitions = r.get("transitions") or []
    if transitions:
        ids = []
        for t in transitions:
            for rule in t["rules"]:
                if rule["id"] not in ids:
                    ids.append(rule["id"])
        rows = []
        for t in transitions:
            by_id = {rule["id"]: rule for rule in t["rules"]}
            cells = tuple(_chip(by_id[i]["status"]) if i in by_id else "—" for i in ids)
            rows.append((f"{esc(t['between'][0])} → {esc(t['between'][1])}",
                         _chip(t["status"]),
                         f"<span class='num'>{t['plies_dropped']}</span>") + cells)
        short = {"continuity": "Continuity", "surface_plies": "Surface",
                 "adjacent_drops": "Adjacent", "angle_pairs": "Pairs",
                 "symmetry": "Symmetry", "poisson_mismatch": "Poisson", "taper": "Length"}
        out.append("<h2>Zone boundaries</h2>"
                   + _table(["Boundary", "Result", "Dropped"]
                            + [short.get(i, i) for i in ids], rows))
        detail = []
        for t in transitions:
            items = "".join(
                f"<li>{_chip(rule['status'])} <strong>{esc(rule['id'].replace('_', ' '))}"
                f"</strong>: {esc(rule['message'])} <span class='note'>"
                f"[{esc(rule['source'])}]</span></li>" for rule in t["rules"])
            dropped = ", ".join(esc(d["label"]) for d in t["dropped"]) or "none"
            extra = f" · {esc(t['note'])}" if t.get("note") else ""
            detail.append(
                f"<details{' open' if t['status'] != 'pass' else ''}><summary>"
                f"{esc(t['between'][0])} → {esc(t['between'][1])} {_chip(t['status'])}"
                f"</summary><p class='note'>Thicker zone: {esc(t['thicker'])}. Dropped "
                f"toward {esc(t['thinner'])}: {dropped}. Plies matched by "
                f"{esc(t['matched_by'])}{extra}.</p><ul class='reasons'>{items}</ul>"
                f"</details>")
        out.append("<div class='card'>" + "".join(detail) + "</div>")
    if r.get("ply_map"):
        out.append("<h2>Ply map</h2><p class='note'>Every ply of every zone, top ply "
                   "first. A filled cell means the ply is in that zone; an outline means "
                   "it is not. The row label gives the ply's number in the combined stack "
                   "and its angle.</p>"
                   + _ply_map(r["ply_map"], [z["name"] for z in zones]))
    if r.get("not_covered"):
        items = "".join(f"<li>{esc(x)}</li>" for x in r["not_covered"])
        out.append(f"<h2>Not covered by this check</h2><div class='card'>"
                   f"<ul class='reasons'>{items}</ul></div>")
    return out


def _drape_sections(r, out_dir):
    out = []
    checks = r.get("checks", {})
    rows = []
    sr = checks.get("static_residual")
    if sr:
        rows.append(("Static residual", _chip(sr["status"]),
                     f"{_fmt(sr['value_N_rms'])} N RMS = "
                     f"{_fmt((sr['fraction_of_mean_vertex_load'] or 0) * 100)}% of mean "
                     f"vertex load (tolerance 25%, fp32 floor about 20%)"))
    gap = checks.get("interlayer_gap")
    if gap:
        rows.append(("Interlayer gap", _chip(gap["status"]),
                     f"max {_fmt(gap['max_mm'])} mm (pass bar {gap['pass_threshold_mm']:g} mm), "
                     f"growth {_fmt(gap['growth_mm_per_s'], 2)} mm/s"))
    en = checks.get("energy_constancy")
    if en:
        rows.append(("Energy constancy", _chip(en["status"]),
                     f"drift {_fmt(en['elastic_drift_J'])} J over {_fmt(en['hold_window_s'])} s"))
    pr = checks.get("stability_probe")
    if pr and "after" in pr:
        gap_txt = (f"; gap {_fmt(pr['kicked'].get('gap_max_mm'))} → "
                   f"{_fmt(pr['after'].get('gap_max_mm'))} mm"
                   if "gap_max_mm" in pr["after"] else "")
        rows.append(("Stability probe", _chip(pr["status"]),
                     f"{pr['amplitude_m'] * 1000:.2g} mm kick, "
                     f"{'recovered' if pr['recovered'] else 'did not recover'} in "
                     f"{pr['steps']} steps{gap_txt}"))
    if rows:
        out.append("<h2>Checks</h2>" + _table(["Check", "Result", "Measurement"], rows))
    hold = r.get("hold")
    if hold:
        out.append(f"<div class='card'><strong>About the hold.</strong> {esc(hold['note'])}</div>")
    figs = [(out_dir / "before.png", "Before: the laminate at rest, pinned at its corners"),
            (out_dir / "after.png", "After: draped; colour is the gap between plies")]
    figs = [_img(p, c) for p, c in figs if p.exists()]
    if figs:
        out.append("<h2>Frames</h2><div class='figs'>" + "".join(figs) + "</div>")
    return out


def render_html(report: dict, out_dir=None) -> str:
    out_dir = Path(out_dir) if out_dir else None
    verdict = report.get("verdict", "ERROR")
    kind = {"design_screen": "Design screen", "drape_preview": "Drape preview",
            "zone_check": "Zone check"}.get(report.get("kind"), "Screening")
    parts = [
        f"<h1>{esc(report.get('config_name', ''))}</h1>",
        f"<p class='sub'>{kind} · PlyGate screening report</p>",
        f"<p><span class='chip big {_VERDICT_CLASS.get(verdict, 'info')}'>"
        f"{esc(verdict.replace('_', ' '))}</span></p>",
        f"<div class='banner'>{esc(report.get('disclaimer', ''))}</div>",
    ]
    reasons = report.get("reasons") or []
    if reasons:
        items = "".join(f"<li>{esc(x)}</li>" for x in reasons)
        parts.append(f"<h2>Why</h2><div class='card'><ul class='reasons'>{items}</ul></div>")
    findings = (report.get("envelope") or {}).get("findings") or []
    if findings:
        rows = [(_chip({"reject": "fail"}.get(f["severity"], f["severity"])),
                 esc(f["check"].replace("_", " ")), esc(f["message"])) for f in findings]
        parts.append(("<h2>Notes</h2>" if report.get("kind") == "zone_check"
                      else "<h2>Envelope findings</h2>")
                     + _table(["Severity", "Check", "Finding"], rows))
    if report.get("kind") == "design_screen":
        parts += _screen_sections(report)
    elif report.get("kind") == "zone_check":
        parts += _zone_sections(report)
    elif report.get("kind") == "drape_preview":
        parts += _drape_sections(report, out_dir or Path("."))
    prov = report.get("provenance", {})
    rt = report.get("runtime") or {}
    env = rt.get("environment") or {}
    kv = [("Run id", prov.get("run_id")), ("Created (UTC)", prov.get("created_utc")),
          ("PlyGate", f"{prov.get('plygate_version')} (commit {prov.get('git_commit') or 'n/a'})"),
          ("Config file", f"{prov.get('config_file')} · sha256 {prov.get('config_sha256')}"),
          ("Python / platform", f"{prov.get('python')} · {prov.get('platform')}"),
          ("Packages", ", ".join(f"{k} {v}" for k, v in (prov.get("packages") or {}).items() if v))]
    if rt:
        kv += [("Device", env.get("gpu") or env.get("device")),
               ("Checkpoint", f"{rt.get('checkpoint')} · sha256 {rt.get('checkpoint_sha256')}"),
               ("Wall-clock", f"{rt.get('wallclock_s')} s")]
    dl = "".join(f"<dt>{esc(k)}</dt><dd class='mono'>{esc(v)}</dd>" for k, v in kv if v)
    parts.append(f"<h2>Provenance</h2><div class='card'><dl class='kv'>{dl}</dl></div>")
    parts.append(f"<footer>Schema {esc(report.get('schema_version'))} · the full data "
                 f"is in <code>screening_report.json</code> next to this file.</footer>")
    title = f"{report.get('config_name', 'PlyGate')} — {verdict.replace('_', ' ')}"
    return ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>{esc(title)}</title><style>{CSS}</style></head><body>"
            f"<div class='wrap'>{''.join(parts)}</div></body></html>\n")


def write_html(report: dict, out_dir) -> Path:
    path = Path(out_dir) / HTML_FILENAME
    path.write_text(render_html(report, out_dir), encoding="utf-8")
    return path
