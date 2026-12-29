"""Complete the 10 s and 60 s inference inputs using the frozen benchmark hashes."""

from argparse import ArgumentParser
import gzip
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from configuration_tuning.common import confined
from evaluation_protocol import load_frozen_protocol
from predict_policy_c_public import load_inputs


DEFAULT_PROTOCOL = Path(__file__).resolve().parents[1] / "revised-paper/revision/protocol/protocol.json"
PROVIDER_URLS = {
    "TSPLIB": "https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/{filename}.gz",
    "VLSI": "https://www.math.uwaterloo.ca/tsp/vlsi/{filename}",
}


def verify_geometry(data, expected_hash, instance):
    # Waterloo's published text uses CRLF for some instances. Accept a line-ending
    # conversion only when it produces the exact frozen bytes.
    for candidate in (data, data.replace(b"\r\n", b"\n")):
        if sha256(candidate).hexdigest() == expected_hash:
            return candidate
    raise ValueError(f"{instance} does not match its frozen SHA-256")


def read_geometry(group, filename, testing_data):
    if testing_data is not None:
        return confined(testing_data, Path(group) / filename).read_bytes()
    if group not in PROVIDER_URLS:
        raise ValueError(f"{filename} is missing from the downloaded starter bundle")
    url = PROVIDER_URLS[group].format(filename=filename)
    data = subprocess.check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "30", url])
    return gzip.decompress(data) if group == "TSPLIB" else data


def install_geometry(destination, data):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.close()
            os.link(temporary, destination)
        except FileExistsError:
            if destination.read_bytes() != data:
                raise ValueError(f"Existing file differs from the frozen input: {destination}")
        finally:
            temporary.unlink()


def assemble(input_root, protocol, testing_data):
    budgets = (10, 60)
    inputs = [input_root / f"public_eval_{budget}s_inputs" for budget in budgets]
    if any(not (directory / "selection.json").is_file() for directory in inputs):
        raise ValueError("Extract the public input starter bundle under --input-root first")

    ids = protocol["_splits"]["test"]
    for instance in ids:
        meta = protocol["_manifest"][instance]
        group = meta["group"]
        filename = f"{instance}.tsp"
        relative = Path(meta["source_folder"]) / group / filename
        destinations = [confined(directory / "public_data", relative) for directory in inputs]
        existing = [path for path in destinations if path.exists()]
        if existing:
            data = existing[0].read_bytes()
        else:
            data = read_geometry(group, filename, testing_data)
        expected_hash = meta["instance_sha256"]
        frozen = verify_geometry(data, expected_hash, instance)
        for path in destinations:
            if path.exists():
                if path.read_bytes() != frozen:
                    raise ValueError(f"Existing file differs from the frozen input: {path}")
            else:
                install_geometry(path, frozen)

    for budget, directory in zip(budgets, inputs):
        _, geometries, features = load_inputs(directory, protocol, budget)
        print(f"Verified {budget} s inputs with {len(geometries)} geometries and {len(features)} RF feature rows.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True, help="Directory containing the extracted starter bundle.")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--testing-data", type=Path, help="Read missing files from a local tsp_instances_testing directory instead of downloading them.")
    args = parser.parse_args()
    try:
        assemble(args.input_root, load_frozen_protocol(args.protocol), args.testing_data)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Input assembly failed: {error}\n")


if __name__ == "__main__":
    main()
