"""Build and invoke auditable copies of the supplied EAX and MAOS snapshots.

Original sources are never changed. All substitutions are checked against the supplied
snapshot and fail closed if a different version is supplied. No historical solutions,
old binaries, or TSPLIB examples are copied into a managed build or run directory.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

HELPERS = Path(__file__).resolve().parent / "managed"
EAX_DEFAULTS = {"population": 200, "children": 100, "depth": 20}
MAOS_DEFAULTS = {"N": 100, "Cd": 1.0, "Nmtm": 20, "Knni": 20}
EAX_GENERATION_CAP = 100  # Preserve supplied generation/convergence behavior in every arm.
MAOS_CYCLE_CAP = 500  # Preserve supplied project cycle cap; parent also enforces wall time.


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replace(path: Path, old: str, new: str, count: int = 1) -> None:
    text = path.read_text(encoding="utf-8-sig")
    if text.count(old) != count:
        raise ValueError(f"Unsupported source snapshot: {path.name}: expected {count} matches for {old!r}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def _copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _source_dir(root: Path, name: str) -> Path:
    for parent in (root, root / "source code for five solvers"):
        candidate = parent / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Missing collected source folder {name} under {root}")


def prepare_managed_sources(source_root: Path, build_root: Path) -> dict:
    """Copy and instrument the pinned collected snapshots; safely reuse unchanged copies."""
    source_root, build_root = Path(source_root).resolve(), Path(build_root).resolve()
    eax_source = _source_dir(source_root, "Edge-Assembly-Crossover-master")
    maos_source = _source_dir(source_root, "MAOS-TSP-master")
    sources = list(eax_source.glob("*.hpp")) + [eax_source / "main.cpp"]
    sources += sorted((maos_source / "source").rglob("*.java"))
    sources += sorted(p for p in (maos_source / "myprojects/setting").rglob("*") if p.is_file() and p.name != ".DS_Store")
    sources += [maos_source / "build.xml"]
    helpers = sorted(p for p in HELPERS.iterdir() if p.is_file() and p.suffix in (".java", ".cpp", ".hpp", ".c"))
    origin_hashes = {str(p.relative_to(source_root)): _sha(p) for p in sources}
    helper_hashes = {p.name: _sha(p) for p in helpers}
    marker = build_root / "managed_sources.json"
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous["original_sha256"] != origin_hashes or previous["helper_sha256"] != helper_hashes:
            raise ValueError("Sources/instrumentation changed: choose a new empty build directory")
        for relative, digest in previous["managed_sha256"].items():
            if _sha(build_root / relative) != digest:
                raise ValueError(f"Managed source modified after preparation: {relative}")
        return previous
    for name in ("eax", "maos"):
        if (build_root / name).exists():
            raise FileExistsError(f"Refusing to overwrite existing unmanaged directory {build_root / name}")
    build_root.mkdir(parents=True, exist_ok=True)
    eax = build_root / "eax"
    maos = build_root / "maos"
    for path in eax_source.glob("*.hpp"):
        _copy(path, eax / path.name)
    for path in (maos_source / "source").rglob("*.java"):
        _copy(path, maos / path.relative_to(maos_source))
    for path in (maos_source / "myprojects/setting").rglob("*"):
        if path.is_file() and path.name != ".DS_Store":
            _copy(path, maos / path.relative_to(maos_source))
    _copy(maos_source / "build.xml", maos / "build.xml")
    for folder, original in ((eax, eax_source), (maos, maos_source)):
        for name in ("README.md", "LICENSE", "LICENSE.md", "LICENSE.txt"):
            if (original / name).is_file():
                _copy(original / name, folder / name)

    _copy(HELPERS / "eax_main.cpp", eax / "main.cpp")
    _copy(HELPERS / "srs_eax_events.hpp", eax / "srs_eax_events.hpp")
    for path in eax.glob("*.hpp"):
        # Linux filesystems are case-sensitive; the snapshot includes mixed case names.
        text = path.read_text(encoding="utf-8-sig").replace('"Individual.hpp"', '"individual.hpp"').replace('"Tour.hpp"', '"tour.hpp"')
        path.write_text(text, encoding="utf-8")
    param = eax / "parameter.hpp"
    _replace(param, "static const int TRIAL = 10;", "static const int TRIAL = 1;")
    for key in ("POPULATION", "CHILDREN", "DEPTH"):
        _replace(param, f"static const int {key}", f"static int {key}")
    tour = eax / "tour.hpp"
    _replace(tour, '#include "node.hpp"', '#include "node.hpp"\n#include "srs_eax_events.hpp"\n#include <sstream>\n#include <cmath>')
    text = tour.read_text()
    start = text.index("    void input_file(")
    end = text.index("    int euc_2d(", start)
    text = text[:start] + '''    void input_file(const std::string& filename) {
        std::ifstream input(filename);
        if (!input) throw std::runtime_error("Cannot open instance");
        std::string line;
        size = 0;
        bool section = false, euclidean = false;
        while (std::getline(input, line)) {
            if (line.find("DIMENSION") == 0) {
                size_t pos = line.find(':');
                std::istringstream value(line.substr(pos == std::string::npos ? 9 : pos + 1));
                value >> size;
            }
            if (line.find("EDGE_WEIGHT_TYPE") == 0) euclidean = line.find("EUC_2D") != std::string::npos;
            if (line.find("NODE_COORD_SECTION") == 0) { section = true; break; }
        }
        if (!section || !euclidean || size < 3) throw std::runtime_error("Expected canonical EUC_2D TSPLIB");
        tour.resize(size);
        for (int i = 0; i < size; ++i) {
            if (!(input >> tour[i].id >> tour[i].x >> tour[i].y) || tour[i].id != i + 1)
                throw std::runtime_error("Expected canonical node IDs in order 1..n");
        }
    }

    void srs_emit_order(const std::vector<std::vector<int> >& cost) const {
        std::vector<int> nodes;
        long long sum = 0;
        for (int i = 0; i < size; ++i) {
            nodes.push_back(tour[i].id - 1);
            sum += cost[tour[i].id][tour[(i + 1) % size].id];
        }
        srs_record_tour(nodes, sum);
    }

''' + text[end:]
    tour.write_text(text)
    _replace(tour, "while(depth < DEPTH){", "while(depth < DEPTH && list_itr != NNlist[tour[p1].id].end()){")
    _replace(tour, "                    improve = true;", "                    improve = true;\n                    srs_emit_order(cost);")
    individual = eax / "individual.hpp"
    _replace(individual, "    int fitness;", "    long long fitness;")
    _replace(individual, "        fitness /= 2;", '''        fitness /= 2;
        std::vector<int> nodes;
        int previous = 0, current = 1;
        for (int i = 0; i < cycle.size; ++i) {
            if (current < 1 || current > cycle.size) throw std::runtime_error("Invalid EAX adjacency");
            nodes.push_back(current - 1);
            int next = cycle.tour[current - 1].left != previous ? cycle.tour[current - 1].left : cycle.tour[current - 1].right;
            previous = current;
            current = next;
        }
        if (current != 1) throw std::runtime_error("Incomplete EAX cycle");
        srs_record_tour(nodes, fitness);''')
    _replace(individual, "        cycle.t_opt(cost, NNlist);", "        cycle.srs_emit_order(cost);\n        cycle.t_opt(cost, NNlist);")
    _replace(individual, "                while(depth < DEPTH){", "                while(depth < DEPTH && list_itr != NNlist[current].end()){")
    _replace(individual, "            int p1, p2, p3, p4;", "            int p1 = 0, p2 = 0, p3 = 0, p4 = 0;")
    _replace(individual, "            // 繋ぎ変え", '''            // The original dereferences uninitialized p1..p4 when its depth-limited
            // list contains no node outside the smallest subtour. Use a valid bridge.
            if (min_distance == INT_MAX) {
                for (int a = 1; a <= cycle.size; ++a) {
                    if (numbering[a - 1] != mapping[0].second.first) continue;
                    for (int b = 1; b <= cycle.size; ++b) {
                        if (numbering[a - 1] == numbering[b - 1]) continue;
                        switch_edge_evaluate(a, cycle.tour[a - 1].left, b, cycle.tour[b - 1].left,
                            p1, p2, p3, p4, min_distance, cost);
                        switch_edge_evaluate(a, cycle.tour[a - 1].right, b, cycle.tour[b - 1].right,
                            p1, p2, p3, p4, min_distance, cost);
                    }
                }
            }
            if (!p1) throw std::runtime_error("No EAX subtour bridge");
            // 繋ぎ変え''')
    _replace(eax / "eax.hpp", "rand(1, stockA.size - 1)", "rand(1, stockA.size)")

    for helper in ("ManagedEvents.java", "ManagedRandom.java", "ManagedClock.java"):
        _copy(HELPERS / helper, maos / "source/Kernel/srs" / helper)
    _copy(HELPERS / "managed_clock.c", maos / "native/managed_clock.c")
    for path in (maos / "source").rglob("*.java"):
        if path.parent.name == "srs":
            continue
        text = path.read_text(encoding="utf-8-sig")
        text = text.replace("Math.random()", "srs.ManagedRandom.nextDouble()")
        text = text.replace("new Random().nextInt()", "srs.ManagedRandom.nextInt()")
        path.write_text(text, encoding="utf-8")
    internal = maos / "source/Permutation/implement/TSP/represent/InternalRepresentation.java"
    _replace(internal, "    this.dataStorager = problemData;", "    this.dataStorager = problemData;\n    srs.ManagedEvents.configure(problemData);")
    encoded = maos / "source/Kernel/maosKernel/memory/EncodedState.java"
    _replace(encoded, "    this.encodeValue = encodeValue;", "    this.encodeValue = encodeValue;\n    srs.ManagedEvents.consider(searchState, encodeValue);")
    linked = maos / "source/Kernel/maosKernel/behavior/scratch/LinkedScratchSearch.java"
    _replace(linked, "    return incumbentSearch.generate(trialState);", "    srs.ManagedEvents.considerTour(trialState.getSearchState());\n    return incumbentSearch.generate(trialState);")
    greedy = maos / "source/Permutation/implement/TSP/behavior/greedy/Basic3OPT.java"
    _replace(greedy, "      return true;\n    }\n    return false;", "      srs.ManagedEvents.considerTour(tour);\n      return true;\n    }\n    return false;")
    history = maos / "source/Kernel/maosKernel/infoIO/historical/HistoricalStateHandler.java"
    _replace(history, "    isOpt = initHistoryState(historyState, virtualLandscape);", "    historyState.removeEncodeInfo(); // SRS: never load external history or optimal tours\n    isOpt = false;")
    # Disable target/lower-bound stopping even if someone supplies a stale project file.
    _replace(history, "    return (isOpt && EncodedStateHandler.evaluate(virtualLandscape, state, historyState)) || isLowerBoundState(state);", "    return false; // SRS: incumbent quality only; no target-based stopping")
    swarm = maos / "source/Kernel/maosKernel/infoIO/setting/SwarmSettings.java"
    _replace(swarm, '    opt = TypeConverter.toDouble(getValue("opt"));', '    opt = TypeConverter.toDouble(getValue("opt"));\n    System.out.println("SRS_EFFECTIVE_MAOS N="+N+" Nact="+Nact+" T="+T+" Tcon="+Tcon+" DUP_TIMES="+DUP_TIMES);\n    srs.ManagedEvents.parameter("N", N);\n    srs.ManagedEvents.parameter("Nact", Nact);\n    srs.ManagedEvents.parameter("T", T);\n    srs.ManagedEvents.parameter("Tcon", Tcon);\n    srs.ManagedEvents.parameter("DUP_TIMES", DUP_TIMES);')
    nn = maos / "source/Permutation/implement/TSP/behavior/neighbor/NearNeighborManager.java"
    _replace(nn, '    Knni = TypeConverter.toInteger(getValue("Knni"));', '    Knni = TypeConverter.toInteger(getValue("Knni"));\n    System.out.println("SRS_EFFECTIVE_MAOS Knni="+Knni);\n    srs.ManagedEvents.parameter("Knni", Knni);')
    recombine = maos / "source/Permutation/implement/TSP/behavior/combine/eax/AbsEAXRecombinator.java"
    _replace(recombine, '    Nmtm = TypeConverter.toInteger(getValue("Nmtm"));', '    Nmtm = TypeConverter.toInteger(getValue("Nmtm"));\n    System.out.println("SRS_EFFECTIVE_MAOS Cd="+Cd+" Nmtm="+Nmtm);\n    srs.ManagedEvents.parameter("Cd", Cd);\n    srs.ManagedEvents.parameter("Nmtm", Nmtm);')
    recipe = maos / "myprojects/setting/TSP/solver/STD_PRB_3Opt_REAX"
    _replace(recipe, "-P bitRatio < R_LS: bitRatio", "-P bitRatio < R_LS: bit_Ratio\n-P Knni < R_NN:Knni")
    build_xml = maos / "build.xml"
    _replace(build_xml, 'value="1.6"', 'value="1.8"', count=2)
    # These helper classes need no third-party JARs. Build explicitly with javac below.
    managed_files = [p for folder in (eax, maos) for p in folder.rglob("*") if p.is_file()]
    result = {
        "schema_version": "srs_managed_sources_v1",
        "original_sha256": origin_hashes,
        "helper_sha256": helper_hashes,
        "managed_sha256": {str(p.relative_to(build_root)): _sha(p) for p in sorted(managed_files)},
        "normalizations": {
            "EAX": {"trials": 1, "generation_cap": EAX_GENERATION_CAP, "preserve_fitness_convergence_stop": True,
                    "repairs": ["case-sensitive includes", "canonical EUC_2D parser", "bounded nearest-neighbor iteration", "valid fallback when subtour has no depth-limited bridge", "include final node in AB-cycle random start", "64-bit fitness accumulator"]},
            "MAOS": {"DUP_TIMES": 1, "T": MAOS_CYCLE_CAP, "Tcon": -1, "Nact": -1, "Topology": "FullConnect",
                     "recipe": "STD_PRB_3Opt_REAX", "history_loading": False, "target_stopping": False,
                     "all_random_paths_seeded": True, "java_release": 8,
                     "wall_clock": "JNI clock_gettime(CLOCK_MONOTONIC), identical to parent"},
        },
    }
    marker.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _run_build(command: list[str], cwd: Path, log: Path) -> None:
    process = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.write_text(process.stdout)
    if process.returncode:
        raise RuntimeError(f"Build failed ({process.returncode}); see {log}\n{process.stdout[-3000:]}")


def build_managed(build_root: Path, jobs: int = 1) -> dict:
    """Compile C++11 EAX and Java-8-compatible MAOS; never use supplied stale binaries."""
    build_root = Path(build_root).resolve()
    if not (build_root / "managed_sources.json").is_file():
        raise ValueError("Call prepare_managed_sources before build_managed")
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    c_compiler = shutil.which(os.environ.get("CC", "cc"))
    javac, jar = shutil.which("javac"), shutil.which("jar")
    if not compiler or not c_compiler or not javac or not jar:
        raise RuntimeError("Build requires C/C++ compilers and a JDK providing javac, jar and JNI headers")
    binary = build_root / "bin"
    binary.mkdir(exist_ok=True)
    _run_build([compiler, "-O3", "-DNDEBUG", "-std=c++11", str(build_root / "eax/main.cpp"), "-o", str(binary / "srs_eax")], build_root / "eax", build_root / "eax_build.log")
    classes = build_root / "maos/classes"
    classes.mkdir(exist_ok=True)
    java_sources = sorted((build_root / "maos/source").rglob("*.java"))
    # javac argument files quote paths containing spaces; these are not shell commands.
    argument_file = build_root / "maos/javac_sources.txt"
    argument_file.write_text("\n".join('"' + str(p).replace("\\", "\\\\").replace('"', '\\"') + '"' for p in java_sources) + "\n")
    version = subprocess.run([javac, "-version"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout
    release_args = ["-source", "8", "-target", "8"] if re.search(r"javac 1\.8\.", version) else ["--release", "8"]
    _run_build([javac, "-encoding", "UTF-8", *release_args, "-d", str(classes), "@" + str(argument_file)], build_root / "maos", build_root / "maos_build.log")
    _run_build([jar, "cfe", str(binary / "srs_maos.jar"), "maosKernel.MAOSExecuter", "-C", str(classes), "."], build_root / "maos", build_root / "maos_jar.log")
    java_settings = subprocess.run([javac, "-J-XshowSettings:properties", "-version"],
                                  text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True).stdout
    matched_home = re.search(r"^\s*java\.home\s*=\s*(.+)$", java_settings, re.MULTILINE)
    java_home = Path(matched_home.group(1).strip()) if matched_home else Path(javac).resolve().parent.parent
    if not (java_home / "include/jni.h").is_file():
        raise RuntimeError(f"Cannot locate JDK JNI headers under {java_home}; use a full JDK")
    system = platform.system()
    if system not in ("Linux", "Darwin"):
        raise RuntimeError("The common monotonic-clock adapter requires Linux or macOS")
    library = binary / ("libsrs_clock.dylib" if system == "Darwin" else "libsrs_clock.so")
    flags = ["-dynamiclib"] if system == "Darwin" else ["-shared", "-fPIC"]
    _run_build([c_compiler, "-O3", "-std=c99", *flags, "-I", str(java_home / "include"),
                "-I", str(java_home / "include" / ("darwin" if system == "Darwin" else "linux")),
                str(build_root / "maos/native/managed_clock.c"), "-o", str(library)],
               build_root / "maos", build_root / "maos_clock_build.log")
    (build_root / "managed_build.json").write_text(json.dumps({
        "schema_version": "srs_managed_build_v1", "java_home": str(java_home),
        "compiler": compiler, "c_compiler": c_compiler, "javac_version": version.strip(),
        "runtime_extras": {str(library.relative_to(build_root)): _sha(library)},
        "binaries": {"EAX": _sha(binary / "srs_eax"), "MAOS": _sha(binary / "srs_maos.jar")},
    }, indent=2, sort_keys=True) + "\n")
    return {"EAX": str(binary / "srs_eax"), "MAOS": str(binary / "srs_maos.jar")}


def effective_configuration(solver: str, config: dict, seed: int) -> dict:
    solver = solver.upper()
    defaults = EAX_DEFAULTS if solver == "EAX" else MAOS_DEFAULTS if solver == "MAOS" else None
    if defaults is None:
        raise ValueError(f"Not a managed solver: {solver}")
    unknown = set(config) - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown {solver} parameters: {sorted(unknown)}")
    result = {**defaults, **config}
    for key in result:
        if key == "Cd":
            value = float(result[key])
            if not (0.5 <= value <= 2.0):
                raise ValueError("Cd must be in [0.5, 2]")
        else:
            value = int(result[key])
            if isinstance(result[key], bool) or value != float(result[key]) or value < (2 if key == "population" else 1):
                raise ValueError(f"Invalid {solver} parameter {key}")
        result[key] = value
    if isinstance(seed, bool) or int(seed) != seed or not (0 <= seed <= 2_147_483_647):
        raise ValueError("Seed must be an integer in [0, 2147483647]")
    return {**result, "seed": int(seed)}


def command_for_managed(solver: str, binary: Path, instance_path: Path,
                        config: dict, seed: int, run_dir: Path) -> list[str]:
    """Create isolated MAOS project settings and return argv (parent must set cwd=run_dir)."""
    solver, binary = solver.upper(), Path(binary).resolve()
    instance_path, run_dir = Path(instance_path).resolve(), Path(run_dir).resolve()
    values = effective_configuration(solver, config, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "requested_effective_config.json").write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")
    if solver == "EAX":
        return [str(binary), str(instance_path), str(values["population"]), str(values["children"]), str(values["depth"]), str(seed)]
    java = shutil.which("java")
    if not java:
        raise RuntimeError("MAOS execution requires Java 8 or later")
    base_setting = binary.parent.parent / "maos/myprojects/setting"
    setting = run_dir / "setting"
    if setting.exists():
        raise FileExistsError(f"Refusing to reuse a MAOS project: {setting}")
    shutil.copytree(base_setting, setting)
    instance_dir = run_dir / "tasks/TSP/instance"
    instance_dir.mkdir(parents=True)
    _copy(instance_path, instance_dir / "srs_instance.tsp")
    # Absolute project/output paths and an empty solution folder prevent shared state.
    (run_dir / "tasks/TSP/solution").mkdir()
    project = setting / "kernel/projectIO.par"
    project.write_text(f"defaultProjectPath={run_dir / 'tasks/TSP'}\ndefaultProblemSuffixes=.tsp\nsolutionSuffix=.sln\nOptimumFlags=.opt\nResHOME={run_dir / 'results'}\n")
    aliases = f"Cd={values['Cd']},Nmtm={values['Nmtm']},Knni={values['Knni']}"
    clock_library = binary.parent / ("libsrs_clock.dylib" if platform.system() == "Darwin" else "libsrs_clock.so")
    if not clock_library.is_file():
        raise FileNotFoundError(f"Missing compiled MAOS monotonic-clock library: {clock_library}")
    return [java, "-Xms32m", "-Xmx1024m", f"-Dsrs.clockLibrary={clock_library}", f"-Dsrs.seed={seed}", f"-DSET_PATH={setting}",
            "-jar", str(binary), "TSP:Problem=srs_instance", f"N={values['N']}", "Nact=-1",
            f"T={MAOS_CYCLE_CAP}", "Tcon=-1", "DUP_TIMES=1", "Tout=100000000",
            "Topology=FullConnect", f"solver=STD_PRB_3Opt_REAX:{aliases}"]


def parse_effective_stdout(solver: str, stdout: str) -> dict:
    """Read actual C++ variables / Java shortcutInit fields, rather than requested values."""
    if solver.upper() == "EAX":
        matches = re.findall(r"^SRS_EFFECTIVE (\{.*\})$", stdout, flags=re.MULTILINE)
        if not matches:
            raise ValueError("EAX did not echo effective parameters")
        return json.loads(matches[-1])
    values = {}
    for line in stdout.splitlines():
        if line.startswith("SRS_EFFECTIVE_MAOS "):
            for key, value in re.findall(r"(\w+)=([-+\d.eE]+)", line):
                values[key] = float(value) if key == "Cd" else int(value)
    required = set(MAOS_DEFAULTS) | {"DUP_TIMES", "Nact", "T", "Tcon"}
    if not required <= values.keys():
        raise ValueError(f"MAOS did not echo effective parameters: missing {sorted(required - values.keys())}")
    return values
