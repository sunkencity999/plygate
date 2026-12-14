"""Load cases from a table, the way a finite element model exports them.

A loads table is a CSV file with one row per panel and load case:

    panel,load_case,type,nx,ny,nxy,mx,my,mxy
    P101,LC1 2.5g pull-up,limit,-160,0,20,0,0,0
    P101,LC2 gust,limit,-95,-12,48,0,0,0
    P102,LC1 2.5g pull-up,limit,-210,0,35,0,0,0

* `panel` is optional.  When the column is present a screen uses the rows whose
  panel equals the one it asked for (by default the config's `name`).
* `load_case` names the row (`name`, `case` and `subcase` are accepted too).
* `type` is `limit` or `ultimate`; blank means limit.
* `nx, ny, nxy` are running loads and `mx, my, mxy` running moments, in the
  laminate axes (x is the 0-degree direction), tension positive.  A blank cell
  is zero.
* Units are N/mm and N (N·mm per mm) unless the config says `units: lbf_in`,
  which reads lbf/in and lbf (lbf·in per in), or `units: n_m` (N/m and N), for
  a model in inches and pounds or in metres and newtons.
* Blank lines and lines starting with `#` are ignored.

A finite element program reports shell forces in the element (or material)
coordinate system.  PlyGate takes the numbers as they are: it is the user's
job to export them in the axes the layup is written in.
"""
import csv
from pathlib import Path

from ..common import ConfigError, sha256_file

UNITS = {
    # name -> (factor to N/mm for running loads, factor to N for running moments,
    #          factor to N/mm for transverse shear)
    "n_mm": (1.0, 1.0, 1.0),
    "lbf_in": (0.1751268352, 4.4482216153, 0.1751268352),
    "n_m": (1e-3, 1.0, 1e-3),
}
UNIT_LABELS = {"n_mm": "N/mm and N", "lbf_in": "lbf/in and lbf", "n_m": "N/m and N"}

_ALIASES = {"load_case": "name", "loadcase": "name", "case": "name", "subcase": "name",
            "lc": "name", "panel_id": "panel", "zone": "panel", "comment": "notes",
            "note": "notes"}
RUNNING = ("nx", "ny", "nxy")
MOMENTS = ("mx", "my", "mxy")
SHEARS = ("qx", "qy")
_TEXT = ("panel", "name", "type", "condition", "notes")
_NUMERIC = RUNNING + MOMENTS + SHEARS + ("delta_t_c",)
COLUMNS = _TEXT + _NUMERIC


def _clean(header):
    key = str(header or "").strip().lower().replace(" ", "_").replace("-", "_")
    return _ALIASES.get(key, key)


def read_table(path):
    """Parse a loads CSV.  Returns (rows, columns): rows are dicts keyed by the
    cleaned column names, with text left as text and numbers as floats in the
    file's own units."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"loads file not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as fh:
        lines = [ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ConfigError(f"{path.name}: the loads file is empty")
    reader = csv.reader(lines)
    header = [_clean(h) for h in next(reader)]
    for col in header:
        if col not in COLUMNS:
            raise ConfigError(f"{path.name}: unknown column '{col}'. Allowed columns: "
                              f"{', '.join(COLUMNS)} (load_case is accepted for name).")
    if len(set(header)) != len(header):
        raise ConfigError(f"{path.name}: a column appears twice in the header")
    if "name" not in header:
        raise ConfigError(f"{path.name}: needs a 'load_case' column naming each row")
    if not any(c in header for c in RUNNING + MOMENTS + SHEARS):
        raise ConfigError(f"{path.name}: has no load columns (nx, ny, nxy, mx, my, mxy)")
    rows = []
    for n, cells in enumerate(reader, start=2):
        if len(cells) > len(header) and any(c.strip() for c in cells[len(header):]):
            raise ConfigError(f"{path.name}, data row {n - 1}: more cells than columns")
        row = {}
        for col, cell in zip(header, cells):
            cell = cell.strip()
            if col in _TEXT:
                row[col] = cell
            elif cell:
                try:
                    row[col] = float(cell)
                except ValueError:
                    raise ConfigError(f"{path.name}, data row {n - 1}, column '{col}': "
                                      f"expected a number, got {cell!r}") from None
        if not row.get("name"):
            raise ConfigError(f"{path.name}, data row {n - 1}: the load case has no name")
        rows.append(row)
    if not rows:
        raise ConfigError(f"{path.name}: the loads file has a header but no rows")
    return rows, header


def load_cases(path, panel=None, units="n_mm"):
    """Load-case mappings (as they would be written under `loads:` in a config,
    in N/mm and N) for one panel, plus a record of where they came from."""
    key = str(units).strip().lower().replace("/", "_")
    if key not in UNITS:
        raise ConfigError(f"loads_file.units: must be one of {', '.join(UNITS)}; "
                          f"got {units!r}")
    f_run, f_mom, f_shear = UNITS[key]
    rows, header = read_table(path)
    name = Path(path).name
    if "panel" in header:
        panels = sorted({r.get("panel", "") for r in rows})
        if panel is None:
            raise ConfigError(f"{name}: the table has a panel column; say which panel "
                              f"to use (panels in the file: {', '.join(panels[:12])}"
                              f"{', ...' if len(panels) > 12 else ''})")
        chosen = [r for r in rows if r.get("panel", "") == str(panel)]
        if not chosen:
            raise ConfigError(f"{name}: no rows for panel '{panel}'. Panels in the "
                              f"file: {', '.join(panels[:12])}"
                              f"{', ...' if len(panels) > 12 else ''}")
    else:
        chosen = rows
    out = []
    for r in chosen:
        lc = {"name": r["name"]}
        if r.get("type"):
            lc["type"] = r["type"]
        if r.get("condition"):
            lc["condition"] = r["condition"]
        for col in RUNNING:
            if col in r:
                lc[col] = r[col] * f_run
        for col in MOMENTS:
            if col in r:
                lc[col] = r[col] * f_mom
        for col in SHEARS:
            if col in r:
                lc[col] = r[col] * f_shear
        if "delta_t_c" in r:
            lc["delta_t_c"] = r["delta_t_c"]
        out.append(lc)
    names = [lc["name"] for lc in out]
    if len(set(names)) != len(names):
        dup = next(n for n in names if names.count(n) > 1)
        raise ConfigError(f"{name}: load case '{dup}' appears more than once"
                          + (f" for panel '{panel}'" if "panel" in header else ""))
    source = {"file": name, "sha256": sha256_file(path), "units": UNIT_LABELS[key],
              "panel": str(panel) if "panel" in header else None,
              "rows_used": len(out), "rows_in_file": len(rows)}
    return out, source


def panels_in(path):
    """Panel ids in a loads table, in file order (empty when there is no panel column)."""
    rows, header = read_table(path)
    if "panel" not in header:
        return []
    seen = []
    for r in rows:
        if r.get("panel", "") not in seen:
            seen.append(r.get("panel", ""))
    return seen
