"""Reading Nastran text files.

`read_f06_shell_forces` reads the shell element force tables of a printed output
file (.f06) from a static run: membrane forces, bending moments and transverse
shear forces per unit length at the centre of each CQUAD4, CQUAD8, CQUADR,
CTRIA3, CTRIA6 and CTRIAR element, by subcase.

Two things to know about the numbers.

* They are in the coordinate system Nastran printed them in: the element system,
  or the material system when the table says so.  PlyGate takes x as the 0-degree
  direction of the layup, so the two must agree.
* Nastran's bending moments have the opposite sign to the laminate-theory
  moments PlyGate uses.  In Nastran a positive MX puts the bottom surface
  (z = -t/2, where ply 1 is) in tension; in laminate theory a positive Mx puts the
  top in tension.  `panel_loads` flips the three moments.  (Checked against the
  stress output of the same file in the tests.)
"""
import csv
import re
from pathlib import Path

from ..common import ConfigError

_TITLE = re.compile(r"^FORCESIN(?:QUADRILATERAL|TRIANGULAR)ELEMENTS\((QUAD4|QUAD8|QUADR|"
                    r"TRIA3|TRIA6|TRIAR)\)")
_SPACED = re.compile(r"^\s*(?:[A-Z(]\s){5,}")
_SUBCASE = re.compile(r"SUBCASE\s+(\d+)\s*$")
COMPONENTS = ("fx", "fy", "fxy", "mx", "my", "mxy", "qx", "qy")


def _floats(tokens):
    try:
        return [float(t) for t in tokens]
    except ValueError:
        return None


def read_f06_shell_forces(path):
    """-> (records, info).  Each record: subcase, label, element, type and the eight
    force components at the element centre, exactly as printed."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Nastran output file not found: {path}")
    records, seen = [], {}
    subcase, label = 1, ""
    table = None                    # element type of the table being read
    corner_rows = False             # the table has a GRID-ID column
    with path.open(encoding="latin-1") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("1"):            # carriage control: new page
                table = None
                continue
            m = _SUBCASE.search(line)
            if m:
                subcase = int(m.group(1))
                label = line[1:m.start()].strip()
                continue
            squeezed = line.replace(" ", "")
            m = _TITLE.match(squeezed)
            if m:
                table, corner_rows = m.group(1), False
                continue
            if _SPACED.match(line):             # the title of some other table
                table = None
                continue
            if table is None:
                continue
            if "GRID-ID" in line:
                corner_rows = True
                continue
            tokens = line[1:].split()
            if len(tokens) == 10 and tokens[0].isdigit() and tokens[1].startswith("CEN/"):
                values = _floats(tokens[2:])
            elif len(tokens) == 9 and tokens[0].isdigit() and not corner_rows:
                values = _floats(tokens[1:])
            else:
                continue                        # a corner row, a heading or a blank
            if values is None:
                continue
            element = int(tokens[0])
            key = (subcase, element)
            if key in seen:
                raise ConfigError(
                    f"{path.name}: element {element} has more than one force result in "
                    f"subcase {subcase}. This reader handles static runs with one "
                    f"result per element and subcase")
            seen[key] = True
            rec = {"subcase": subcase, "label": label, "element": element, "type": table}
            rec.update(zip(COMPONENTS, values))
            records.append(rec)
    if not records:
        raise ConfigError(
            f"{path.name}: no shell element force tables found. The run needs "
            f"FORCE(PRINT) = ALL (or a set) in case control, and the file must be the "
            f"printed .f06 output of a static solution")
    info = {"file": path.name,
            "subcases": sorted({r["subcase"] for r in records}),
            "elements": len({r["element"] for r in records}),
            "element_types": sorted({r["type"] for r in records})}
    return records, info


def _element_ids(text, where):
    """'101 THRU 110, 205 207' or '101-110;205' -> a list of element ids."""
    text = re.sub(r"(?i)\s*(?:thru|through|:)\s*", "-", str(text))
    text = re.sub(r"\s*-\s*", "-", text)
    out = []
    for part in re.split(r"[,;\s]+", text.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise ConfigError(f"{where}: cannot read element list item {part!r}")
        first, last = int(m.group(1)), int(m.group(2) or m.group(1))
        if last < first:
            raise ConfigError(f"{where}: range {part!r} runs backwards")
        out.extend(range(first, last + 1))
    return out


def read_panel_map(path):
    """A CSV with columns `panel` and `elements` -> {panel: [element ids]}.
    A panel may take several rows; an element list may use ranges
    ('1001 THRU 1024', '1001-1024')."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"panel map not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as fh:
        lines = [ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ConfigError(f"{path.name}: the panel map is empty")
    reader = csv.reader(lines)
    header = [h.strip().lower() for h in next(reader)]
    header = ["elements" if h in ("element", "eid", "eids", "element_ids") else h
              for h in header]
    if "panel" not in header or "elements" not in header:
        raise ConfigError(f"{path.name}: needs the columns 'panel' and 'elements'")
    ip, ie = header.index("panel"), header.index("elements")
    panels = {}
    for n, cells in enumerate(reader, start=1):
        cells = [c.strip() for c in cells]
        if len(cells) <= max(ip, ie) or not cells[ip]:
            raise ConfigError(f"{path.name}, data row {n}: needs a panel and its elements")
        # a list written without quotes spills into the cells to the right
        listed = " ".join(cells[ie:]) if ie == len(header) - 1 else cells[ie]
        ids = _element_ids(listed, f"{path.name}, data row {n}")
        if not ids:
            raise ConfigError(f"{path.name}, data row {n}: panel '{cells[ip]}' lists no "
                              f"elements")
        panels.setdefault(cells[ip], []).extend(ids)
    owner = {}
    for panel, ids in panels.items():
        if len(set(ids)) != len(ids):
            raise ConfigError(f"{path.name}: panel '{panel}' lists an element twice")
        for e in ids:
            if e in owner:
                raise ConfigError(f"{path.name}: element {e} is in panels "
                                  f"'{owner[e]}' and '{panel}'")
            owner[e] = panel
    return panels


REDUCTIONS = ("mean", "elements", "both")


def panel_loads(records, panels, reduce="mean"):
    """Loads-table rows (see `loads.py`) for each panel and subcase.

    * `mean`: one load case per subcase, the plain average of each component over
      the panel's elements.  Right for panel buckling when the mesh is even; it
      is not weighted by element area, which the output file does not give.
    * `elements`: one load case per subcase and element.  Right for strength,
      where the worst element governs; severe for buckling, because it treats each
      element's load as acting on the whole panel.
    * `both`: the two together.

    Moments change sign to the laminate-theory convention (see the module note).
    """
    if reduce not in REDUCTIONS:
        raise ConfigError(f"reduce: must be one of {', '.join(REDUCTIONS)}; got {reduce!r}")
    by_key = {(r["subcase"], r["element"]): r for r in records}
    subcases = sorted({r["subcase"] for r in records})
    labels = {r["subcase"]: r["label"] for r in records}
    have = {r["element"] for r in records}
    rows, missing = [], {}
    sign = {"mx": -1.0, "my": -1.0, "mxy": -1.0}
    names = dict(zip(COMPONENTS, ("nx", "ny", "nxy", "mx", "my", "mxy", "qx", "qy")))

    def row(panel, name, values, notes):
        out = {"panel": panel, "name": name}
        for comp in COMPONENTS:
            out[names[comp]] = sign.get(comp, 1.0) * values[comp] + 0.0
        out["notes"] = notes
        return out

    for panel, ids in panels.items():
        absent = [e for e in ids if e not in have]
        if absent:
            missing[panel] = absent
        ids = [e for e in ids if e in have]
        if not ids:
            continue
        for sc in subcases:
            recs = [by_key[(sc, e)] for e in ids if (sc, e) in by_key]
            if not recs:
                continue
            tag = f" {labels[sc]}" if labels.get(sc) else ""
            if reduce in ("mean", "both"):
                mean = {c: sum(r[c] for r in recs) / len(recs) for c in COMPONENTS}
                rows.append(row(panel, f"subcase {sc}{tag}", mean,
                                f"mean of {len(recs)} element(s)"))
            if reduce in ("elements", "both"):
                for r in recs:
                    rows.append(row(panel, f"subcase {sc}{tag} element {r['element']}", r,
                                    f"{r['type']} centre"))
    if not rows:
        raise ConfigError("none of the elements in the panel map have force results in "
                          "the output file")
    return rows, missing


def write_loads_table(rows, path, header_lines=()):
    cols = ("panel", "load_case", "nx", "ny", "nxy", "mx", "my", "mxy", "qx", "qy", "notes")
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        for line in header_lines:
            fh.write(f"# {line}\n")
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([r["panel"], r["name"]]
                       + [f"{r[c]:.7g}" for c in cols[2:10]] + [r["notes"]])
