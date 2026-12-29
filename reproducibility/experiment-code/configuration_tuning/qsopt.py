"""Inspect static QSopt inputs before a native compiler or linker consumes them.

An ar filename does not identify its target platform. These checks inspect every
object member and never load or execute code from the supplied library/header.
The subsequent native build still needs a real compile/link probe.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import platform
import re
import struct
import sys

from .common import ConfigurationError, PROJECT_ROOT, file_hash


_ELF_ARCHITECTURES = {3: "i386", 40: "arm", 62: "x86_64", 183: "aarch64", 243: "riscv"}
_COFF_ARCHITECTURES = {0x014C: ("i386", 32), 0x8664: ("x86_64", 64),
                       0xAA64: ("aarch64", 64), 0x01C0: ("arm", 32), 0x01C4: ("arm", 32)}
_MACH_ARCHITECTURES = {7: "i386", 12: "arm", 0x01000007: "x86_64", 0x0100000C: "aarch64"}


def _error(message):
    raise ConfigurationError(f"Invalid/incompatible QSopt library: {message}")


def _architecture(value):
    value = str(value).strip().lower()
    return {"amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64",
            "i686": "i386", "i586": "i386", "i486": "i386"}.get(value, value)


def _object_description(data, name):
    if data.startswith(b"\x7fELF"):
        if len(data) < 16 or data[4] not in (1, 2) or data[5] not in (1, 2) or data[6] != 1:
            _error(f"malformed ELF identification in {name}")
        bits, endian = (32 if data[4] == 1 else 64), ("little" if data[5] == 1 else "big")
        minimum = 52 if bits == 32 else 64
        if len(data) < minimum:
            _error(f"truncated ELF{bits} header in {name}")
        prefix = "<" if endian == "little" else ">"
        object_type, machine, version = struct.unpack_from(prefix + "HHI", data, 16)
        header_size = struct.unpack_from(prefix + "H", data, 40 if bits == 32 else 52)[0]
        if object_type != 1 or version != 1 or header_size < minimum or header_size > len(data):
            _error(f"{name} is not a complete relocatable ELF object")
        return {"format": "ELF", "bits": bits, "endianness": endian, "machine": machine,
                "architecture": _ELF_ARCHITECTURES.get(machine, f"unknown_elf_machine_{machine}")}
    magic = data[:4]
    mach = {b"\xce\xfa\xed\xfe": (32, "little"), b"\xfe\xed\xfa\xce": (32, "big"),
            b"\xcf\xfa\xed\xfe": (64, "little"), b"\xfe\xed\xfa\xcf": (64, "big")}
    if magic in mach:
        bits, endian = mach[magic]
        minimum = 28 if bits == 32 else 32
        if len(data) < minimum:
            _error(f"truncated Mach-O header in {name}")
        machine, _, object_type = struct.unpack_from(("<" if endian == "little" else ">") + "III", data, 4)
        if object_type != 1:
            _error(f"{name} is not a relocatable Mach-O object")
        return {"format": "Mach-O", "bits": bits, "endianness": endian, "machine": machine,
                "architecture": _MACH_ARCHITECTURES.get(machine, f"unknown_macho_cpu_{machine}")}
    if len(data) >= 2:
        machine = struct.unpack_from("<H", data)[0]
        if machine in _COFF_ARCHITECTURES:
            if len(data) < 20:
                _error(f"truncated COFF header in {name}")
            _, section_count, _, symbol_offset, symbol_count, optional_size, _ = struct.unpack_from("<HHIIIHH", data)
            if optional_size != 0 or section_count == 0 or 20 + 40 * section_count > len(data):
                _error(f"{name} is not a complete relocatable COFF object")
            if symbol_count and (symbol_offset < 20 + 40 * section_count or symbol_offset + 18 * symbol_count + 4 > len(data)):
                _error(f"truncated COFF symbol table in {name}")
            architecture, bits = _COFF_ARCHITECTURES[machine]
            return {"format": "COFF", "bits": bits, "endianness": "little", "machine": machine,
                    "architecture": architecture}
    _error(f"unsupported object format in member {name!r}; expected ordinary ELF, Mach-O, or COFF objects")


def inspect_qsopt_archive(path):
    """Describe all homogeneous object members in a GNU/BSD regular ar archive."""
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    if raw.startswith(b"!<thin>\n"):
        _error("thin archives reference external objects; supply a self-contained static archive")
    if raw[:8] != b"!<arch>\n":
        _error("expected a regular ar static archive")
    members, offset, string_table = [], 8, None
    while offset < len(raw):
        if len(raw) - offset < 60:
            _error("truncated ar member header")
        header = raw[offset:offset + 60]
        if header[58:60] != b"`\n":
            _error("invalid ar member header terminator")
        try:
            name = header[:16].decode("ascii").strip()
            size_text = header[48:58].decode("ascii").strip()
            if not size_text.isdecimal():
                raise ValueError("invalid size")
            size = int(size_text)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ConfigurationError("Invalid/incompatible QSopt library: non-ASCII member name/size") from exc
        start, end = offset + 60, offset + 60 + size
        if end > len(raw) or end + size % 2 > len(raw):
            _error(f"truncated ar member/padding: {name}")
        payload = raw[start:end]
        if name == "//":
            if string_table is not None:
                _error("duplicate GNU filename table")
            string_table = payload
        else:
            members.append((name, payload))
        offset = end + size % 2
    objects, indices = [], 0
    for encoded_name, payload in members:
        name = encoded_name
        if encoded_name.startswith("#1/"):
            try:
                length = int(encoded_name[3:])
            except ValueError as exc:
                raise ConfigurationError("Invalid/incompatible QSopt library: malformed BSD extended filename") from exc
            if not 0 < length <= len(payload):
                _error("truncated BSD extended filename")
            try:
                name = payload[:length].rstrip(b"\0").decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ConfigurationError("Invalid/incompatible QSopt library: invalid BSD filename") from exc
            payload = payload[length:]
        elif re.fullmatch(r"/\d+", encoded_name):
            index = int(encoded_name[1:])
            if string_table is None or index >= len(string_table):
                _error("GNU filename offset is outside its table")
            tail = string_table[index:]
            end = tail.find(b"/\n")
            if end < 0:
                _error("unterminated GNU long filename")
            try:
                name = tail[:end].decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ConfigurationError("Invalid/incompatible QSopt library: invalid GNU filename") from exc
        elif encoded_name not in ("/", "/SYM64/"):
            name = encoded_name.removesuffix("/")
        if name in ("/", "/SYM64/", "__.SYMDEF", "__.SYMDEF SORTED", "__.SYMDEF_64", "__.SYMDEF_64 SORTED"):
            indices += 1
            continue
        if not name:
            _error("empty object member name")
        objects.append({"name": name, "size_bytes": len(payload), **_object_description(payload, name)})
    if not objects:
        _error("archive has no relocatable object members")
    signature_fields = ("format", "bits", "endianness", "machine", "architecture")
    first = objects[0]
    if any(any(obj[key] != first[key] for key in signature_fields) for obj in objects[1:]):
        _error("archive mixes object formats/architectures; every member must target the same platform")
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "archive_format": "ar",
            **{key: first[key] for key in signature_fields}, "object_count": len(objects),
            "index_member_count": indices, "members": objects}


def resolve_qsopt_dir(explicit=None, project_root=PROJECT_ROOT):
    """Use a packaged platform-specific library, never an unrelated platform's one."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    if platform.system() != "Linux":
        return None
    architecture = _architecture(platform.machine())
    if architecture not in {"x86_64", "aarch64"}:
        return None
    candidate = Path(project_root).resolve() / "dependencies" / "qsopt" / f"linux-{architecture}"
    return candidate if candidate.is_dir() else None


def _inspect_header(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    guard = re.fullmatch(r"#\s*ifndef\s+(\w+)", lines[0]) if lines else None
    if guard is None or not any(re.fullmatch(r"#\s*define\s+" + re.escape(guard[1]), line) for line in lines[1:3]):
        raise ConfigurationError("QSopt header has no complete outer include guard")
    depth = 0
    for line in lines:
        match = re.match(r"#\s*(if|ifdef|ifndef|else|elif|endif)\b", line)
        if match is None:
            continue
        directive = match[1]
        if directive in {"if", "ifdef", "ifndef"}:
            depth += 1
        elif directive == "endif":
            depth -= 1
            if depth < 0:
                raise ConfigurationError("QSopt header has an unmatched #endif")
        elif depth == 0:
            raise ConfigurationError("QSopt header has an unmatched conditional branch")
    if depth != 0 or not re.fullmatch(r"#\s*endif", lines[-1]):
        raise ConfigurationError("QSopt header is incomplete or has an unclosed include guard")
    if not re.search(r"\btypedef\b[^;]*\bQSprob\s*;", text, flags=re.S) or any(not re.search(r"\b" + function + r"\s*\(", text) for function in ("QScreate_prob", "QSfree_prob")):
        raise ConfigurationError("QSopt header is missing the expected QSprob/QScreate_prob/QSfree_prob API")
    return guard[1]


def validate_qsopt(qsopt_dir, *, system=None, machine=None, bits=None):
    """Fail closed on unsupported object platforms before compiling Concorde."""
    directory = Path(qsopt_dir).expanduser().resolve()
    for name in ("qsopt.a", "qsopt.h"):
        if not (directory / name).is_file():
            raise ConfigurationError(f"Missing QSopt dependency: {directory / name}")
    description = inspect_qsopt_archive(directory / "qsopt.a")
    system = platform.system() if system is None else system
    architecture = _architecture(platform.machine() if machine is None else machine)
    bits = struct.calcsize("P") * 8 if bits is None else bits
    expected = None
    if system == "Linux" and architecture in {"x86_64", "aarch64", "i386"}:
        expected = ("ELF", {"x86_64": 62, "aarch64": 183, "i386": 3}[architecture])
    elif system == "Darwin" and architecture in {"x86_64", "aarch64"}:
        expected = ("Mach-O", {"x86_64": 0x01000007, "aarch64": 0x0100000C}[architecture])
    if expected is None:
        raise ConfigurationError(f"Unsupported QSopt host platform: {system}/{architecture}/{bits}-bit")
    if description["format"] != expected[0] or description["machine"] != expected[1] or description["bits"] != bits or description["endianness"] != sys.byteorder:
        raise ConfigurationError(f"QSopt targets {description['format']} {description['bits']}-bit {description['architecture']} ({description['endianness']} endian), but this host needs {expected[0]} {bits}-bit {architecture}; obtain or build a matching QSopt library")
    guard = _inspect_header(directory / "qsopt.h")
    return {"directory": str(directory), "compatible": True, "archive": description,
            "header_sha256": file_hash(directory / "qsopt.h"), "header_guard": guard,
            "host": {"system": system, "machine": architecture, "bits": bits}}
