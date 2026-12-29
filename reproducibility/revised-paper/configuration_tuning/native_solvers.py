"""Prepare instrumented *copies* of Linkern, Concorde and LKH; no downloads.

The supplied source trees remain read-only. Native event timestamps use the
parent's CLOCK_MONOTONIC epoch, and tours always use canonical zero-based IDs.
Exact Concorde requires a separately supplied QSopt library/header directory.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

PATCH_VERSION = "srs_native_events_v6"
_NATIVE = Path(__file__).resolve().parent / "native"


def _replace(path: Path, old: str, new: str, count: int = 1) -> None:
    text = path.read_text()
    found = text.count(old)
    if found != count:
        raise ValueError(f"Source anchor mismatch in {path}: expected {count}, found {found}: {old[:90]!r}")
    path.write_text(text.replace(old, new))


def _include(path: Path, header: str = "srs_events.h") -> None:
    text = path.read_text()
    # Insert after machdefs, which must precede ordinary Concorde headers.
    anchor = '#include "machdefs.h"' if '#include "machdefs.h"' in text else '#include "LKH.h"'
    _replace(path, anchor, anchor + '\n#include "' + header + '"')


def _copy(source: Path, destination: Path) -> None:
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns(
        ".git", ".DS_Store", "*.o", "*.a", "*.exe", "LKH", "linkern", "concorde"))


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != ".DS_Store"):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _instrumentation_identity() -> dict[str, Any]:
    return {"patcher_sha256": _file_digest(Path(__file__)),
            "helper_sha256": {p.name: _file_digest(p) for p in sorted(_NATIVE.iterdir()) if p.is_file()}}


def _verify_source_marker(build_root: Path, marker: dict[str, Any]) -> None:
    if marker.get("instrumentation") != _instrumentation_identity():
        raise ValueError("Native instrumentation changed; use a fresh build directory")
    tracked = marker.get("patched_file_sha256")
    if not isinstance(tracked, dict) or not tracked:
        raise ValueError("Native source marker lacks tracked-source hashes; use a fresh build directory")
    for relative, expected in tracked.items():
        path = (build_root / relative).resolve()
        if not path.is_relative_to(build_root) or not path.is_file() or _file_digest(path) != expected:
            raise ValueError(f"Prepared native source changed: {relative}; use a fresh build directory")


def _patch_qsopt_strongbranch(path: Path) -> None:
    text = path.read_text()
    signature = "\nint CClp_strongbranch (CClp *lp, int *candidatelist, int ncand,\n"
    if text.count(signature) != 1:
        raise ValueError(f"QSopt strong-branch function anchor mismatch in {path}")
    start = text.index(signature) + 1
    end = text.index("\n}", start) + 2
    old = text[start:end]
    if "/* Hack until we understand what is happening */" not in old or "QSopt_strongbranch (lp->p" not in old:
        raise ValueError(f"Expected the original QSopt strong-branch adapter in {path}")
    _replace(path, old, (_NATIVE / "qsopt_strongbranch.c").read_text().rstrip())


def _patch_dfs_exact_prune(path: Path) -> None:
    text = path.read_text()
    start = text.index("\nint CCtsp_easy_dfs_brancher (") + 1
    end = text.index("\nint CCtsp_do_interactive_branch (", start)
    body = text[start:end]
    verify = "        rval = CCtsp_verify_lp_prune (lp, &prune, silent);"
    decline = ('            fprintf (stderr, "exact pricing could not prune the search\\n");\n'
               '            rval = 1; goto CLEANUP;')
    if body.count(verify) != 3 or body.count(decline) != 2:
        raise ValueError(f"DFS prune anchors differ from the original source in {path}")
    body = body.replace(verify, "        rval = srs_verify_dfs_prune (lp, &prune, silent);")
    body = body.replace(decline, '            CCtsp_free_bigdual (&lp->exact_dual);\n'
                        '            printf ("Exact pricing declined pruning, continuing the search\\n");\n'
                        '            fflush (stdout);')
    helper = (_NATIVE / "concorde_dfs_prune.c").read_text().rstrip()
    path.write_text(text[:start] + helper + "\n\n" + body + text[end:])


def _patch_concorde(root: Path) -> None:
    # Autoconf's supplied 1999 platform scripts predate modern Linux/macOS.
    # Fast paths preserve the true architecture; compiler feature tests remain
    # responsible for ABI/headers. No historical i686 spoofing is used.
    guess = root / "config.guess"
    guess.write_text('''#!/bin/sh
case "`uname -s`:`uname -m`" in
  Linux:x86_64) echo x86_64-pc-linux-gnu; exit 0;;
  Linux:aarch64) echo aarch64-unknown-linux-gnu; exit 0;;
  Darwin:arm64) echo aarch64-apple-darwin`uname -r`; exit 0;;
  Darwin:x86_64) echo x86_64-apple-darwin`uname -r`; exit 0;;
esac
''' + guess.read_text())
    sub = root / "config.sub"
    sub.write_text('''#!/bin/sh
case "$1" in
  x86_64-*-linux-gnu*|aarch64-*-linux-gnu*|x86_64-*-darwin*|aarch64-*-darwin*) echo "$1"; exit 0;;
esac
''' + sub.read_text())
    for header in ("srs_events.h", "srs_events_impl.h"):
        shutil.copy2(_NATIVE / header, root / "INCLUDE" / header)
    _patch_qsopt_strongbranch(root / "LP/lpqsopt.c")
    _patch_dfs_exact_prune(root / "TSP/bcontrol.c")
    # util.c is linked by Linkern and exact Concorde: one global incumbent/map.
    with (root / "UTIL/util.c").open("a") as stream:
        stream.write('\n#include "srs_events_impl.h"\n')
    lk = root / "LINKERN/linkern.c"
    _include(lk)
    _replace(lk, '    *val = cycle_length (ncount, tcyc, &D);',
             '    *val = cycle_length (ncount, tcyc, &D);\n'
             '    srs_event_emit(ncount, (long long)*val, tcyc, (int *)0, 0);')
    # Capture every accepted LK improvement, including improvements inside a
    # long local-search pass that has not returned when the parent times out.
    _replace(lk, '            totalwin += delta;',
             '            totalwin += delta;\n'
             '            if (srs_event_wanted((long long)(*val - totalwin))) {\n'
             '                int *srs_cycle = CC_SAFE_MALLOC(G->ncount, int);\n'
             '                if (!srs_cycle) { fprintf(stderr, "SRS allocation failed\\n"); exit(97); }\n'
             '                CClinkern_flipper_cycle(F, srs_cycle);\n'
             '                srs_event_emit(G->ncount, (long long)(*val - totalwin), srs_cycle, (int *)0, 0);\n'
             '                CC_FREE(srs_cycle, int);\n'
             '            }')
    main = root / "TSP/concorde.c"
    _include(main)
    _replace(main, '    silent = run_silently;',
             '    silent = run_silently;\n'
             '    { char srs_json[512];\n'
             '      sprintf(srs_json,"{\\"C\\":%d,\\"dfs\\":%s,\\"m\\":%s,\\"U\\":%s,\\"seed\\":%d}",\n'
             '          maxchunksize,dfs_branching?"true":"false",multiple_chunker?"true":"false",usebranchcliques?"false":"true",seed);\n'
             '      srs_event_configuration(srs_json); }')
    _replace(main, '        rval = CCutil_datagroup_perm (ncount, &dat, ptour);',
             '        srs_event_set_perm(ncount, ptour);\n'
             '        rval = CCutil_datagroup_perm (ncount, &dat, ptour);')
    # Small exact instances can bypass LK entirely. Capture an actual initial
    # feasible tour before entering their Held--Karp search.
    _replace(main, '            if (ncount == 3) {',
             '            { int srs_i; long long srs_cost = 0;\n'
             '              for(srs_i=0;srs_i<ncount;srs_i++) besttour[srs_i]=srs_i;\n'
             '              for(srs_i=0;srs_i<ncount;srs_i++) srs_cost += CCutil_dat_edgelen(srs_i,(srs_i+1)%ncount,&dat);\n'
             '              srs_event_emit(ncount,srs_cost,besttour,(int *)0,0); }\n'
             '            if (ncount == 3) {')
    branch = root / "TSP/branch.c"
    _include(branch)
    _replace(branch, '        if (tval < lp->upperbound) lp->upperbound = tval;',
             '        srs_event_emit(ncount,(long long)tval,cyc,lp->perm,0);\n'
             '        if (tval < lp->upperbound) lp->upperbound = tval;')
    _replace(branch, '    if (!writeedges) {',
             '    if (dat) srs_event_emit(ncount,(long long)len,tour,perm,0);\n'
             '    if (!writeedges) {')
    bcontrol = root / "TSP/bcontrol.c"
    _include(bcontrol)
    _replace(bcontrol, '    if (ngot == 0) {\n        printf ("TOUR FOUND: %.2f\\n", val);',
             '    if (ngot == 0) {\n'
             '        srs_event_emit(lp->graph.ncount,(long long)val,cyc,lp->perm,0);\n'
             '        printf ("TOUR FOUND: %.2f\\n", val);')
    control = root / "TSP/control.c"
    _include(control)
    _replace(control, '    rval = CCtsp_x_greedy_tour_lk (lp->dat, ncount, xcount, xlist, x,',
             '    srs_event_set_perm(ncount,lp->perm);\n'
             '    rval = CCtsp_x_greedy_tour_lk (lp->dat, ncount, xcount, xlist, x,')
    clk_main = root / "LINKERN/lk_main.c"
    _include(clk_main)
    _replace(clk_main, '    if (in_repeater == -1) in_repeater = ncount;',
             '    if (in_repeater == -1) in_repeater = ncount;\n'
             '    { char srs_json[512];\n'
             '      sprintf(srs_json,"{\\"K\\":%d,\\"I\\":%d,\\"q\\":%d,\\"seed\\":%d,\\"kicks\\":%d,\\"number_runs\\":%d}",kick_type,tour_type,quadtry,seed,in_repeater,number_runs);\n'
             '      srs_event_configuration(srs_json); }')


def _patch_lkh(root: Path) -> None:
    for header in ("srs_events.h", "srs_events_impl.h"):
        shutil.copy2(_NATIVE / header, root / "SRC/INCLUDE" / header)
    _replace(root / "SRC/Makefile", '-O0 -Wall -I$(IDIR) -D$(TREE_TYPE) -g -DDEBUG',
             '-O3 -Wall -I$(IDIR) -D$(TREE_TYPE) -std=gnu99 -fcommon')
    main = root / "SRC/LKHmain.c"
    _include(main, "srs_events_impl.h")
    _replace(main, '\tsystem("pause");', '')
    _replace(main, '    ReadProblem();',
             '    ReadProblem();\n'
             '    { char srs_json[512];\n'
             '      sprintf(srs_json,"{\\"MOVE_TYPE\\":%d,\\"MAX_CANDIDATES\\":%d,\\"PATCHING_C\\":%d,\\"PATCHING_A\\":%d,\\"GAIN23\\":\\"%s\\",\\"RUNS\\":%d,\\"seed\\":%u,\\"STOP_AT_OPTIMUM\\":%s}",MoveType,MaxCandidates,PatchingC,PatchingA,Gain23Used?"YES":"NO",Runs,Seed,StopAtOptimum?"true":"false");\n'
             '      srs_event_configuration(srs_json); }')
    # The header provides declarations in every linked search module. Its
    # helper follows either logical segment successor or normalized successors.
    header = root / "SRC/INCLUDE/LKH.h"
    with header.open("a") as stream:
        stream.write('\n#include "srs_events.h"\nvoid SRSRecordCurrentTour(int logical);\n')
    with main.open("a") as stream:
        stream.write('''
/* Every canonical EUC_2D tour is summed using native Distance, not potentials. */
void SRSRecordCurrentTour(int logical)
{
    Node *node = FirstNode, *next;
    int i, *tour;
    long long cost = 0;
    (void)logical;
    tour = (int *)malloc((size_t)DimensionSaved * sizeof(int));
    if (!tour) { fprintf(stderr,"SRS allocation failed\\n"); exit(97); }
    for (i=0;i<DimensionSaved;i++) {
        tour[i] = node->Id - 1;
        next = node->Suc;
        cost += Distance(node,next);
        node = next;
    }
    srs_event_emit(DimensionSaved,cost,tour,(int *)0,0);
    free(tour);
}
''')
    better = root / "SRC/RecordBetterTour.c"
    _replace(better, '    BetterTour[0] = BetterTour[DimensionSaved];',
             '    SRSRecordCurrentTour(0);\n    BetterTour[0] = BetterTour[DimensionSaved];')
    lk = root / "SRC/LinKernighan.c"
    # SUC respects two/three-level tree reversals; ordinary node->Suc does not.
    _include(lk)
    with lk.open("a") as stream:
        stream.write('''
static void SRSRecordLogicalTour(GainType cost)
{
    int i, *tour;
    Node *node;
    if (!srs_event_wanted((long long)cost)) return;
    tour=(int *)malloc((size_t)DimensionSaved*sizeof(int));
    if (!tour) { fprintf(stderr,"SRS allocation failed\\n"); exit(97); }
    node=FirstNode;
    for(i=0;i<DimensionSaved;i++) { tour[i]=node->Id-1; node=SUC(node); }
    srs_event_emit(DimensionSaved,(long long)cost,tour,(int *)0,0);
    free(tour);
}
''')
    _replace(lk, 'GainType LinKernighan()', 'static void SRSRecordLogicalTour(GainType cost);\n\nGainType LinKernighan()')
    _replace(lk, '    Cost /= Precision;', '    Cost /= Precision;\n    SRSRecordLogicalTour(Cost);')
    _replace(lk, '\n                    StoreTour();', '\n                    StoreTour();\n                    SRSRecordLogicalTour(Cost);')
    _replace(lk, '\n            StoreTour();', '\n            StoreTour();\n            SRSRecordLogicalTour(Cost);', count=1)


def prepare_native_sources(source_root: Path, build_root: Path) -> dict[str, Any]:
    """Create checked, instrumented copies; refuse mixed/repatched work trees."""
    source_root, build_root = Path(source_root).resolve(), Path(build_root).resolve()
    marker = build_root / "native_sources.json"
    source_dirs = {"concorde": source_root / "concorde", "lkh": source_root / "LKH-2.0.9-master"}
    for source in source_dirs.values():
        if not source.is_dir():
            raise FileNotFoundError(f"Missing solver source tree: {source}")
    original_hashes = {name: _tree_digest(path) for name, path in source_dirs.items()}
    if marker.exists():
        result = json.loads(marker.read_text())
        if result.get("patch_version") != PATCH_VERSION or result.get("original_source_sha256") != original_hashes:
            raise ValueError("Existing native build has different sources/patch version; use a fresh build directory")
        _verify_source_marker(build_root, result)
        return result
    build_root.mkdir(parents=True, exist_ok=True)
    for name, path in source_dirs.items():
        destination = build_root / "sources" / name
        if destination.exists():
            raise ValueError(f"Unmarked native source copy already exists: {destination}")
        _copy(path, destination)
    _patch_concorde(build_root / "sources/concorde")
    _patch_lkh(build_root / "sources/lkh")
    result = {"patch_version": PATCH_VERSION, "original_source_sha256": original_hashes,
              "instrumentation": _instrumentation_identity(),
              "sources": {"CLK": str(build_root / "sources/concorde"),
                          "CONCORDE": str(build_root / "sources/concorde"),
                          "LKH": str(build_root / "sources/lkh")},
              "patched_source_sha256": {name: _tree_digest(build_root / "sources" / name) for name in source_dirs},
              # Record only files present before compilation. configure/make can add
              # generated Makefiles, objects and archives without invalidating reuse.
              "patched_file_sha256": {str(p.relative_to(build_root)): _file_digest(p)
                                      for p in sorted((build_root / "sources").rglob("*"))
                                      if p.is_file() and p.name != ".DS_Store"}}
    marker.write_text(json.dumps(result, indent=2) + "\n")
    return result


def _run(command: list[str], cwd: Path, log: Path, env: dict[str, str] | None = None) -> None:
    with log.open("a") as stream:
        stream.write(json.dumps({"command": command, "cwd": str(cwd)}) + "\n")
        stream.flush()
        subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def build_native(build_root: Path, qsopt_dir: Path | None = None, jobs: int = 1) -> dict[str, Any]:
    """Compile release copies. Missing QSopt explicitly leaves exact unavailable."""
    build_root = Path(build_root).resolve()
    if jobs < 1:
        raise ValueError("jobs must be positive")
    marker = build_root / "native_sources.json"
    if not marker.is_file():
        raise ValueError("Run prepare_native_sources before build_native")
    _verify_source_marker(build_root, json.loads(marker.read_text()))
    if qsopt_dir is not None:
        qsopt_dir = Path(qsopt_dir).resolve()
        for filename in ("qsopt.a", "qsopt.h"):
            if not (qsopt_dir / filename).is_file():
                raise FileNotFoundError(qsopt_dir / filename)
    qsopt_hashes = {name: _file_digest(qsopt_dir / name) for name in ("qsopt.a", "qsopt.h")} if qsopt_dir else None
    previous_build = build_root / "native_build.json"
    if previous_build.is_file() and json.loads(previous_build.read_text()).get("qsopt_input_sha256") != qsopt_hashes:
        raise ValueError("LP backend changed after compilation; use a fresh build directory to avoid stale LP objects")
    logs = build_root / "logs"
    logs.mkdir(exist_ok=True)
    concorde = build_root / "sources/concorde"
    lkh = build_root / "sources/lkh"
    # Serial top-level Concorde make controls archive append order; sub-makes
    # otherwise race while writing concorde.a. LKH objects are independent.
    env = dict(os.environ, CFLAGS="-O3 -std=gnu89 -fcommon", CC=os.environ.get("CC", "cc"))
    compiler_path = shutil.which(env["CC"])
    if not compiler_path:
        raise RuntimeError("CC must name an available C compiler executable")
    compiler_version = subprocess.check_output([compiler_path, "--version"], text=True).splitlines()[0]
    recipe = {"compiler_path": str(Path(compiler_path).resolve()),
              "compiler_sha256": _file_digest(Path(compiler_path)),
              "compiler_version": compiler_version,
              "concorde_cflags": env["CFLAGS"],
              "lkh_cflags": "-O3 -Wall -DTWO_LEVEL_TREE -std=gnu99 -fcommon",
              "qsopt_input_sha256": qsopt_hashes}
    recipe_path = build_root / "native_recipe.json"
    if recipe_path.is_file():
        if json.loads(recipe_path.read_text()) != recipe:
            raise ValueError("Native compiler/build recipe changed; use a fresh build directory to avoid stale objects")
    qsopt_compatibility = None
    if qsopt_dir:
        from .qsopt import validate_qsopt
        qsopt_compatibility = validate_qsopt(qsopt_dir)
        probe_dir = build_root / "qsopt_probe"
        probe_dir.mkdir(exist_ok=True)
        probe_source = probe_dir / "link_probe.c"
        probe_source.write_text('#include "qsopt.h"\nint main(void) { QSprob p = QScreate_prob("SRS link probe", QS_MIN); if (p) QSfree_prob(p); return 0; }\n')
        try:
            _run([compiler_path, str(probe_source), "-I", str(qsopt_dir), str(qsopt_dir / "qsopt.a"), "-lm", "-o", str(probe_dir / "link_probe")],
                 probe_dir, logs / "qsopt-link-probe.log", env)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"QSopt compile/link probe failed for this server; inspect {logs / 'qsopt-link-probe.log'} before building Concorde") from exc
    if not recipe_path.is_file():
        # Write before compiling so interrupted builds cannot later mix compiler
        # objects or LP backends without detection.
        recipe_path.write_text(json.dumps(recipe, indent=2, sort_keys=True) + "\n")
    configure = ["sh", "./configure"]
    if qsopt_dir:
        configure += [f"--with-qsopt={qsopt_dir}"]
    _run(configure, concorde, logs / "concorde-build.log", env)
    _run(["make", "concorde.a"], concorde, logs / "concorde-build.log", env)
    _run(["make", "linkern"], concorde / "LINKERN", logs / "concorde-build.log", env)
    if qsopt_dir:
        _run(["make", "concorde"], concorde / "TSP", logs / "concorde-build.log", env)
    (lkh / "SRC/OBJ").mkdir(exist_ok=True)
    _run(["make", f"-j{jobs}", f"CC={env['CC']}", "LKH"], lkh / "SRC", logs / "lkh-build.log")
    binaries = {"CLK": str(concorde / "LINKERN/linkern"), "LKH": str(lkh / "LKH")}
    if qsopt_dir:
        binaries["CONCORDE"] = str(concorde / "TSP/concorde")
    result = {"patch_version": PATCH_VERSION, "binaries": binaries,
              "exact_concorde_available": bool(qsopt_dir),
              "exact_concorde_requirement": "Supply QSopt qsopt.a and qsopt.h built for this host",
              "binary_sha256": {name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for name, path in binaries.items()},
              "compiler": compiler_version,
              "concorde_cflags": env["CFLAGS"], "lkh_cflags": "-O3 -Wall -DTWO_LEVEL_TREE -std=gnu99 -fcommon",
              "qsopt_dir": str(qsopt_dir) if qsopt_dir else None,
              "qsopt_input_sha256": qsopt_hashes,
              "qsopt_compatibility": qsopt_compatibility,
              "build_recipe": recipe}
    (build_root / "native_build.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def command_for_native(solver: str, binary: Path, instance_path: Path,
                       config: dict[str, Any], seed: int, run_dir: Path) -> list[str]:
    """Build a validated command, with no native time/reference/optimum flags."""
    binary, instance_path, run_dir = Path(binary).resolve(), Path(instance_path).resolve(), Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 1 <= seed <= 2147483647:
        raise ValueError("Native solver seed must be an integer in [1, 2147483647]")
    if solver == "CLK":
        allowed = {"K", "I", "q"}
        if set(config) - allowed:
            raise ValueError(f"Unknown CLK parameters: {set(config) - allowed}")
        values = {"K": 3, "I": 4, "q": 2, **config}
        for key, choices in (("K", (0, 1, 2, 3)), ("I", (1, 2, 4)), ("q", (1, 2, 3, 5))):
            if values[key] not in choices or isinstance(values[key], bool):
                raise ValueError(f"Invalid CLK {key}: {values[key]}")
        return [str(binary), "-s", str(seed), "-K", str(values["K"]), "-I", str(values["I"]),
                "-q", str(values["q"]), "-o", str(run_dir / "final.tour"), str(instance_path)]
    if solver == "CONCORDE":
        allowed = {"C", "dfs", "m", "U"}
        if set(config) - allowed:
            raise ValueError(f"Unknown Concorde parameters: {set(config) - allowed}")
        values = {"C": 16, "dfs": False, "m": False, "U": False, **config}
        if values["C"] not in (8, 12, 16):
            raise ValueError("Invalid Concorde chunk_size")
        command = [str(binary), "-s", str(seed), "-C", str(values["C"]), "-o", str(run_dir / "final.tour")]
        for key, flag in (("dfs", "-d"), ("m", "-m"), ("U", "-U")):
            if not isinstance(values[key], bool):
                raise ValueError(f"Concorde {key} must be a boolean")
            if values[key]:
                command.append(flag)
        return command + [str(instance_path)]
    if solver != "LKH":
        raise ValueError(f"Unknown native solver {solver!r}")
    allowed = {"MOVE_TYPE", "MAX_CANDIDATES", "PATCH_PROFILE", "GAIN23", "PATCHING_C", "PATCHING_A"}
    if set(config) - allowed:
        raise ValueError(f"Unknown LKH parameters: {set(config) - allowed}")
    values = {"MOVE_TYPE": 5, "MAX_CANDIDATES": 5, "PATCH_PROFILE": "none", "GAIN23": "YES", **config}
    profiles = {"none": (0, 1), "light": (2, 1), "strong": (3, 2)}
    # spaces.validate_configuration already checks requested domain membership.
    # Here MAX_CANDIDATES is an effective value, possibly clipped to n-1.
    effective_candidates = values["MAX_CANDIDATES"]
    if (values["MOVE_TYPE"] not in (3, 5) or isinstance(effective_candidates, bool) or
            not isinstance(effective_candidates, int) or not 1 <= effective_candidates <= 10 or
            values["PATCH_PROFILE"] not in profiles or values["GAIN23"] not in ("YES", "NO")):
        raise ValueError(f"Invalid LKH configuration: {values}")
    patch_c, patch_a = profiles[values["PATCH_PROFILE"]]
    if values.get("PATCHING_C", patch_c) != patch_c or values.get("PATCHING_A", patch_a) != patch_a:
        raise ValueError("Derived LKH patching values disagree with PATCH_PROFILE")
    parameters = {"PROBLEM_FILE": instance_path, "OUTPUT_TOUR_FILE": run_dir / "final.tour", "RUNS": 10,
                  "SEED": seed, "STOP_AT_OPTIMUM": "NO", "TRACE_LEVEL": 1,
                  "CANDIDATE_SET_TYPE": "ALPHA", "PRECISION": 100, "MOVE_TYPE": values["MOVE_TYPE"],
                  "MAX_CANDIDATES": values["MAX_CANDIDATES"], "PATCHING_C": patch_c, "PATCHING_A": patch_a,
                  "GAIN23": values["GAIN23"]}
    par = run_dir / "solver.par"
    par.write_text("".join(f"{key} = {value}\n" for key, value in parameters.items()))
    return [str(binary), str(par)]
