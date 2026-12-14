"""PlyGate command line.

    plygate screen <config.yaml>      design screen (rules, strength, buckling)
    plygate drape  <config.yaml>      drape preview (learned solver + polish)
    plygate check  <config.yaml>      either one, chosen from the config
    plygate batch  <dir or files...>  screen many configs, write a summary
    plygate validate                  reproduce the published benchmarks
    plygate materials [name]          list the built-in material library

Exit codes
    0 PASS · 1 FAIL · 2 MARGINAL · 3 OUT_OF_ENVELOPE     (about the laminate)
    4 ERROR · 5 INVALID_CONFIG                           (about the run)
"""
import argparse
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

from . import DEFAULT_CHECKPOINT, __version__
from .common import (ConfigError, ERROR, EXIT_CODES, INVALID_CONFIG, REPORT_FILENAME,
                     eprint, load_yaml, worst, write_report)

BANNER = (f"PlyGate {__version__} — laminate pre-screen "
          f"(never FAA certification evidence)")


def detect_kind(path) -> str:
    """'screen', 'drape' or 'zones', from an explicit `kind:` or the keys present."""
    raw = load_yaml(path)
    kind = raw.get("kind")
    if kind in ("screen", "drape", "zones"):
        return kind
    if kind is not None:
        raise ConfigError(f"{Path(path).name}: kind must be 'screen', 'drape' or "
                          f"'zones', got {kind!r}")
    if "layup" in raw or "plies" in raw or "material" in raw:
        return "screen"
    if "laminate" in raw or "drape" in raw:
        return "drape"
    raise ConfigError(f"{Path(path).name}: cannot tell what kind of config this is. "
                      f"A design screen has `material` and `layup`; a drape preview "
                      f"has `laminate` and `drape`.")


def _print_verdict(report, path):
    print(f"\n==== VERDICT: {report['verdict']} ====")
    for r in report.get("reasons", []):
        print(f"  - {r}")
    print(f"screening report: {path}")


def _write_html(report, out_dir, quiet=False):
    try:
        from .html_report import write_html
        p = write_html(report, out_dir)
        if not quiet:
            print(f"readable report:  {p}")
    except Exception as err:  # the HTML page must never change the verdict
        eprint(f"HTML report failed (verdict unaffected): {err}")


def _folder_name(name):
    """A report name as a folder name that every file system accepts."""
    return "".join(ch if ch.isalnum() or ch in "-_.@+" else "_" for ch in str(name)) or "run"


def run_screen(config, out, html=True, quiet=False, loads_file=None, loads_panel=None,
               run_name=None):
    from .laminate import screen
    spec = screen.load_spec(config, loads_file=loads_file, loads_panel=loads_panel)
    if run_name:
        spec.name = run_name
    out_dir = Path(out) / _folder_name(spec.name)
    if not quiet:
        lam = [p.angle_deg for p in spec.plies]
        print(f"design screen: {spec.name}  ({len(lam)} plies, "
              f"{', '.join(spec.materials)}, {len(spec.loads)} load case(s))")
    report = screen.evaluate(spec, config_path=config)
    path = write_report(report, out_dir)
    if html:
        _write_html(report, out_dir, quiet)
    if not quiet:
        for f in report["envelope"]["findings"]:
            print(f"  envelope[{f['severity']}] {f['check']}: {f['message']}")
        _print_verdict(report, path)
    return report


def run_drape(config, out, weights=None, render=True, html=True, quiet=False):
    from .config import load_spec
    from .envelope import evaluate_envelope
    from . import drape_report
    log = (lambda *a: None) if quiet else print
    spec = load_spec(config)
    out_dir = Path(out) / spec.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"drape preview: {spec.name}  (plies={spec.plies}, angles={spec.angles_deg}, "
        f"E1/E2={spec.anisotropy_ratio:.0f}:1, bond k={spec.bond_stiffness:g}, "
        f"bending={spec.bending_stiffness:g}, polish={spec.polish})")

    # ---- envelope guard: refuse confidently-wrong answers up front -----------
    env = evaluate_envelope(spec)
    for f in env.findings:
        log(f"  envelope[{f['severity']}] {f['check']}: {f['message']}")
    summary = None
    if env.status == "reject":
        log("verdict: OUT_OF_ENVELOPE — no solve attempted (the solver's answer "
            "could not be trusted here)")
    else:
        for k, v in env.adjustments.items():
            setattr(spec, k, v)
        from .engine import run_check  # deferred: imports torch/warp
        log(f"solving: learned transient ({spec.iterations} it/step)"
            + ("" if spec.polish == "none"
               else f" -> quasi-static L-BFGS polish @ t={spec.switch_time_s:g}s"))
        summary = run_check(spec, out_dir, weights_path=weights, log=log)

    report = drape_report.evaluate(spec, env, summary, config_path=config)
    path = write_report(report, out_dir)

    if summary is not None and render and summary.get("status") == "complete":
        try:
            from .render import render_frames_isolated
            frames = render_frames_isolated(out_dir, spec.pin_height_m, spec.plies)
            log("frames: " + ", ".join(str(p) for p in frames))
        except Exception as err:  # rendering must never change the verdict
            eprint(f"no before/after pictures (the verdict and the report are "
                   f"unaffected): {err}")
    if html:
        _write_html(report, out_dir, quiet)
    if not quiet:
        _print_verdict(report, path)
    return report


def run_any(config, out, **kw):
    kind = detect_kind(config)
    if kind == "screen":
        return run_screen(config, out, html=kw.get("html", True), quiet=kw.get("quiet", False),
                          loads_file=kw.get("loads_file"), loads_panel=kw.get("loads_panel"))
    if kw.get("loads_file"):
        raise ConfigError("--loads applies to design-screen configs; this is a "
                          f"{'zones' if kind == 'zones' else 'drape preview'} config")
    if kind == "zones":
        from .zones import run_zones
        return run_zones(config, out, html=kw.get("html", True), quiet=kw.get("quiet", False))
    return run_drape(config, out, weights=kw.get("weights"), render=kw.get("render", True),
                     html=kw.get("html", True), quiet=kw.get("quiet", False))


def _failure_report(config, verdict, message):
    """Minimal report for a run that produced no verdict about the laminate."""
    from .common import base_report
    report = base_report("unknown", Path(config).stem, {}, None)
    report.update(verdict=verdict, reasons=[message], exit_code=EXIT_CODES[verdict],
                  checks={}, envelope={"status": "not_evaluated", "findings": []})
    return report


def cmd_batch(args):
    from .batch import run_batch
    return run_batch(args.paths, args.out, html=not args.no_html,
                     render=not args.no_render, weights=args.weights,
                     loads_file=args.loads, all_panels=args.all_panels)


def cmd_validate(args):
    from .validation.runner import run_validation
    return run_validation(args.out, quiet=False, verbose=not args.summary)


def cmd_f06_loads(args):
    from .laminate import nastran
    records, info = nastran.read_f06_shell_forces(args.f06)
    panels = nastran.read_panel_map(args.panels)
    rows, missing = nastran.panel_loads(records, panels, reduce=args.reduce)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    nastran.write_loads_table(rows, args.out, header_lines=(
        f"panel loads from {info['file']} with panel map {Path(args.panels).name}, "
        f"reduction: {args.reduce}",
        "units are the model's; moments are in the laminate-theory sign convention "
        "(opposite to the Nastran print)"))
    print(f"{info['file']}: {info['elements']} shell elements "
          f"({', '.join(info['element_types'])}), subcase(s) "
          f"{', '.join(str(s) for s in info['subcases'])}")
    used = len({r["panel"] for r in rows})
    print(f"wrote {len(rows)} load case(s) for {used} panel(s): {args.out}")
    for panel, ids in missing.items():
        shown = ", ".join(str(e) for e in ids[:8]) + (", ..." if len(ids) > 8 else "")
        print(f"  warning: panel '{panel}': {len(ids)} element(s) have no force "
              f"results in the file ({shown})")
    print("The forces are in the axes Nastran printed them in (element or material). "
          "Check that x is the layup's 0-degree direction, and name the model's "
          "units in the config: loads_file: {path: ..., units: n_mm | lbf_in | n_m}")
    return 0


def cmd_cores(args):
    from .laminate.sandwich import resolve_core, unique_cores
    if args.name:
        for k, v in resolve_core(args.name, args.file).to_report().items():
            print(f"{k:18s} {v}")
        return 0
    print("Built-in sandwich core library (typical values from a maker's handbook — "
          "NOT design values):\n")
    for c in unique_cores(args.file):
        print(f"  {c.name:18s} Ec {c.ec / 1e6:6.0f} MPa  G {c.gl / 1e6:5.0f}/{c.gw / 1e6:<5.0f} MPa "
              f"(L/W)  shear strength {c.fsl / 1e6:.2f}/{c.fsw / 1e6:.2f} MPa  "
              f"{c.description}")
    print("\nplygate cores <name>   shows one in full, with its source.")
    return 0


def cmd_materials(args):
    from .laminate.materials import resolve, unique_materials
    if args.name:
        mat = resolve(args.name, args.file)
        for k, v in mat.to_report().items():
            print(f"{k:18s} {v}")
        return 0
    print("Built-in material library (published typical values — NOT design "
          "allowables):\n")
    for m in unique_materials(args.file):
        t = f"{m.ply_thickness * 1e3:.3f} mm" if m.ply_thickness else "not set "
        print(f"  {m.name:18s} E1 {m.e1 / 1e9:6.1f} GPa  E2 {m.e2 / 1e9:5.2f} GPa  "
              f"ply {t}  {m.description}")
    print("\nplygate materials <name>   shows one in full, with its source.")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="plygate", description=BANNER,
                                     epilog="Exit codes" + __doc__.split("Exit codes")[1],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"plygate {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, drape=False, loads=False):
        p.add_argument("config", type=Path, help="config YAML")
        p.add_argument("--out", type=Path, default=Path("results"),
                       help="output directory (default: results/)")
        p.add_argument("--no-html", action="store_true",
                       help="skip the readable report.html")
        if loads:
            p.add_argument("--loads", type=Path, default=None, metavar="CSV",
                           help="take the load cases from this table (see the "
                                "reference: loads table)")
            p.add_argument("--loads-panel", default=None, metavar="ID",
                           help="which panel's rows to use (default: the config name)")
        if drape:
            p.add_argument("--weights", type=Path, default=None,
                           help=f"NeDO checkpoint (default: vendored {DEFAULT_CHECKPOINT.name})")
            p.add_argument("--no-render", action="store_true",
                           help="skip before/after frame rendering")

    common(sub.add_parser("screen", help="design screen: layup rules, first-ply "
                                         "failure margins, panel buckling"), loads=True)
    common(sub.add_parser("drape", help="drape preview: learned solver + "
                                        "quasi-static polish"), drape=True)
    common(sub.add_parser("check", help="run whichever screen the config describes"),
           drape=True, loads=True)

    b = sub.add_parser("batch", help="screen every config in a folder and write a summary")
    b.add_argument("paths", nargs="+", type=Path, help="config files or folders")
    b.add_argument("--out", type=Path, default=Path("results"))
    b.add_argument("--no-html", action="store_true")
    b.add_argument("--no-render", action="store_true")
    b.add_argument("--weights", type=Path, default=None)
    b.add_argument("--loads", type=Path, default=None, metavar="CSV",
                   help="take every design screen's load cases from this table; each "
                        "config uses the rows whose panel is its name")
    b.add_argument("--all-panels", action="store_true",
                   help="with --loads: screen each config once for every panel in "
                        "the table")

    v = sub.add_parser("validate", help="reproduce the published benchmark results")
    v.add_argument("--out", type=Path, default=None,
                   help="write validation_results.json here")
    v.add_argument("--summary", action="store_true",
                   help="one line per benchmark instead of every value")

    f = sub.add_parser("f06-loads", help="turn the shell forces of a Nastran .f06 "
                                         "into a loads table, by panel")
    f.add_argument("f06", type=Path, help="printed output of a static run with "
                                          "FORCE(PRINT) for the shell elements")
    f.add_argument("--panels", type=Path, required=True, metavar="CSV",
                   help="which elements make up each panel: columns panel, elements "
                        "(for example '1001 THRU 1024')")
    f.add_argument("--out", type=Path, default=Path("loads.csv"),
                   help="the loads table to write (default: loads.csv)")
    f.add_argument("--reduce", choices=("mean", "elements", "both"), default="mean",
                   help="mean: one load case per subcase, the average over the "
                        "panel's elements (default). elements: one per element. "
                        "both: the two together")

    m = sub.add_parser("materials", help="list the built-in material library")
    m.add_argument("name", nargs="?", help="show one material in full")
    m.add_argument("--file", type=Path, default=None, help="use another library file")

    g = sub.add_parser("suggest", help="search for the lightest layup change that "
                                       "makes a failing design screen pass")
    g.add_argument("config", type=Path, help="design screen config YAML (with `layup`)")
    g.add_argument("--out", type=Path, default=Path("results"))
    g.add_argument("--loads", type=Path, default=None, metavar="CSV")
    g.add_argument("--loads-panel", default=None, metavar="ID")
    g.add_argument("--max-added", type=int, default=None, metavar="N",
                   help="most plies the search may add (default: half the ply count, "
                        "at least 8)")
    g.add_argument("--max-evaluations", type=int, default=4000, metavar="N",
                   help="most layups to screen (default 4000)")

    i = sub.add_parser("import-layup", help="turn Nastran PCOMP/PCOMPG cards or a ply "
                                            "table (CSV) into design-screen configs")
    i.add_argument("file", type=Path, help="a Nastran bulk data file, or a ply table "
                                           "saved as .csv")
    i.add_argument("--out", type=Path, default=Path("imported"),
                   help="folder for the configs (default: imported/)")
    i.add_argument("--units", choices=("si", "mm", "in"), default=None,
                   help="Nastran file: its unit system. si = m, Pa; mm = mm, MPa; "
                        "in = in, psi")
    i.add_argument("--pid", type=int, action="append", metavar="ID",
                   help="Nastran file: import only this property (repeatable)")
    i.add_argument("--zone", action="append", metavar="NAME",
                   help="ply table: import only this zone column (repeatable)")
    i.add_argument("--material", default=None, metavar="NAME",
                   help="use this PlyGate material for every ply, in place of the "
                        "file's own")
    i.add_argument("--name", default=None, help="name for the config (single laminate)")
    i.add_argument("--list", action="store_true", help="show what the file holds; write "
                                                       "nothing")
    i.add_argument("--reverse", action="store_true",
                   help="ply table: the first row is the top ply, not the bottom")
    i.add_argument("--thickness-units", choices=("mm", "m", "in"), default="mm",
                   help="ply table: units of the thickness column (default mm)")
    i.add_argument("--ply-thickness-mm", type=float, default=None, metavar="T",
                   help="ply table: use this thickness for every ply")
    i.add_argument("--column", action="append", metavar="ROLE=HEADER", default=[],
                   help="ply table: name a column, e.g. --column angle='Fibre dir'. "
                        "Roles: angle, material, thickness, ply, sequence")

    x = sub.add_parser("export-layup", help="write a config's laminate as Nastran PCOMP "
                                            "and MAT8 cards, or as a ply table")
    x.add_argument("config", type=Path, help="design screen config YAML")
    x.add_argument("--to", choices=("nastran", "csv"), default="nastran")
    x.add_argument("--out", type=Path, default=None, help="file to write")
    x.add_argument("--units", choices=("si", "mm", "in"), default="mm",
                   help="unit system of the Nastran cards (default mm: mm, N, MPa)")
    x.add_argument("--pid", type=int, default=1, help="property id (default 1)")
    x.add_argument("--mid", type=int, default=1, help="first material id (default 1)")
    x.add_argument("--large-field", action="store_true",
                   help="16-character fields, for full precision")
    x.add_argument("--condition", default=None,
                   help="write the material properties of this condition (e.g. ETW)")

    z = sub.add_parser("zones", help="zone-to-zone rules: ply continuity and ply "
                                     "drop-offs between adjacent laminates")
    z.add_argument("file", type=Path, help="a zones config (kind: zones), a ply table "
                                           "with zone columns (.csv), or a Nastran bulk "
                                           "data file")
    z.add_argument("--out", type=Path, default=Path("results"))
    z.add_argument("--no-html", action="store_true")
    z.add_argument("--adjacent", action="append", metavar="A:B",
                   help="ply table or Nastran file: these two zones touch (repeatable). "
                        "Default: consecutive columns of a table; shared element edges "
                        "of a mesh")
    z.add_argument("--material", default=None, metavar="NAME",
                   help="ply table: PlyGate material for every ply")
    z.add_argument("--units", choices=("si", "mm", "in"), default=None,
                   help="Nastran file: its unit system, for thickness and transition "
                        "lengths")
    z.add_argument("--reverse", action="store_true",
                   help="ply table: the first row is the top ply")
    z.add_argument("--thickness-units", choices=("mm", "m", "in"), default="mm")
    z.add_argument("--ply-thickness-mm", type=float, default=None, metavar="T")
    z.add_argument("--column", action="append", metavar="ROLE=HEADER", default=[])

    c = sub.add_parser("cores", help="list the built-in sandwich core library")
    c.add_argument("name", nargs="?", help="show one core in full")
    c.add_argument("--file", type=Path, default=None, help="use another library file")
    return parser


def _utf8_streams():
    """Output uses characters such as σ, ν and ×. On Windows a redirected stream
    defaults to the ANSI code page and would raise on them, so switch it to UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass


def main(argv=None):
    _utf8_streams()
    args = build_parser().parse_args(argv)
    if args.command in ("screen", "drape", "check", "zones"):
        print(BANNER)
    try:
        if args.command == "screen":
            return run_screen(args.config, args.out, html=not args.no_html,
                              loads_file=args.loads,
                              loads_panel=args.loads_panel)["exit_code"]
        if args.command == "drape":
            return run_drape(args.config, args.out, weights=args.weights,
                             render=not args.no_render, html=not args.no_html)["exit_code"]
        if args.command == "check":
            return run_any(args.config, args.out, weights=args.weights,
                           render=not args.no_render, html=not args.no_html,
                           loads_file=args.loads,
                           loads_panel=args.loads_panel)["exit_code"]
        if args.command == "batch":
            return cmd_batch(args)
        if args.command == "validate":
            return cmd_validate(args)
        if args.command == "materials":
            return cmd_materials(args)
        if args.command == "suggest":
            from .suggest import run_suggest
            print(BANNER)
            return run_suggest(args.config, args.out, loads_file=args.loads,
                               loads_panel=args.loads_panel, max_added=args.max_added,
                               max_evaluations=args.max_evaluations)["exit_code"]
        if args.command == "cores":
            return cmd_cores(args)
        if args.command == "f06-loads":
            return cmd_f06_loads(args)
        columns = {}
        for item in getattr(args, "column", None) or []:
            role, sep, header = item.partition("=")
            if not sep or not header:
                raise ConfigError(f"--column: expected ROLE=HEADER, got '{item}'")
            columns[role.strip().lower()] = header.strip()
        if args.command == "zones":
            from .zones import run_zones
            options = {}
            if args.file.suffix.lower() in (".csv", ".tsv", ".txt"):
                options = dict(reverse=args.reverse, thickness_units=args.thickness_units,
                               ply_thickness_mm=args.ply_thickness_mm, columns=columns)
            return run_zones(args.file, args.out, material=args.material, units=args.units,
                             adjacent=args.adjacent, html=not args.no_html,
                             **options)["exit_code"]
        if args.command == "import-layup":
            from .laminate import exchange
            exchange.run_import(args.file, out=args.out, units=args.units, pids=args.pid,
                                zones=args.zone, material=args.material, name=args.name,
                                list_only=args.list, reverse=args.reverse,
                                thickness_units=args.thickness_units,
                                ply_thickness_mm=args.ply_thickness_mm, columns=columns)
            return 0
        if args.command == "export-layup":
            from .laminate import exchange
            exchange.run_export(args.config, to=args.to, out=args.out, units=args.units,
                                pid=args.pid, mid=args.mid, large=args.large_field,
                                condition=args.condition)
            return 0
    except ConfigError as err:
        eprint(f"\n==== {INVALID_CONFIG} ====\n  {err}")
        eprint("Nothing was written. Fix the input and try again."
               if args.command in ("import-layup", "export-layup", "f06-loads")
               else "No screen was run. Fix the config and try again.")
        return EXIT_CODES[INVALID_CONFIG]
    except KeyboardInterrupt:
        eprint("interrupted")
        return EXIT_CODES[ERROR]
    except Exception as err:  # a crash must never look like a design FAIL (1)
        eprint(f"\n==== {ERROR} ====\n  {type(err).__name__}: {err}")
        if os.environ.get("PLYGATE_DEBUG"):
            traceback.print_exc()
        else:
            eprint("  (set PLYGATE_DEBUG=1 for the full traceback)")
        return EXIT_CODES[ERROR]
    return EXIT_CODES[ERROR]


if __name__ == "__main__":
    sys.exit(main())
