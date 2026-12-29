"""Build and validate the shared Policy C reference-tour table."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

from configuration_tuning.common import file_hash, json_hash, read_json, write_json
from evaluation_protocol import ProtocolError, REFERENCE_FIELDS, _reference_rows, get_reference_map, load_frozen_protocol


ROOT = Path(__file__).resolve().parent
PUBLIC_ROOT = ROOT / "revision/public_eval_10s"
REFERENCE_RULES = ("bks-only", "reference-tour-v2")
TABLE_SCHEMA = "srs_policy_c_public_reference_tours_v2"
CAMPAIGN_KIND = "verified_campaign_reference_tour"
CAMPAIGN_STATUS = "verified_feasible_tour"
ORIGIN_COUNTS = {"verified_optimum": 59, CAMPAIGN_KIND: 92}


def require(condition, message):
    if not condition:
        raise ProtocolError(message)


def reference_summary(references):
    return dict(sorted(Counter(row["reference_kind"] for row in references.values()).items()))


def load_public_references(protocol, path, rule="bks-only"):
    """Read frozen reference costs for any supported evaluation cutoff."""
    if rule == "bks-only":
        return get_reference_map(protocol, role="final", path=path)
    require(rule == "reference-tour-v2", f"Unknown public reference rule: {rule}")
    table = read_json(path)
    digest = table.pop("sha256")
    ids = protocol["_splits"]["test"]
    # The v2 table records its original 10s evaluation package. Both endpoints
    # use these same immutable costs from the public reference campaign.
    require(table["schema_version"] == TABLE_SCHEMA and table["reference_rule"] == rule
            and table["protocol_sha256"] == protocol["_protocol_sha256"]
            and table["public_ids_sha256"] == json_hash(ids) and table["cutoff_seconds"] == 10
            and table["policy"] == "C" and digest == json_hash(table),
            "Reference-tour table identity or content hash differs.")
    require([row["instance_id"] for row in table["rows"]] == ids,
            "Reference-tour table must cover the frozen public instances in order.")

    references = {}
    for row in table["rows"]:
        instance_id = row["instance_id"]
        meta = protocol["_manifest"][instance_id]
        require(set(REFERENCE_FIELDS).issubset(row) and row["instance_sha256"] == meta["instance_sha256"]
                and row["edge_weight_type"] == meta["edge_weight_type"]
                and type(row["reference_cost"]) is int and row["reference_cost"] > 0
                and all(isinstance(row[key], str) and row[key].strip()
                        for key in ("reference_source", "verification_method")),
                f"Invalid reference cost, geometry, or provenance: {instance_id}")
        if row["reference_kind"] == CAMPAIGN_KIND:
            require(row["known_optimal"] is False and row["verification_status"] == CAMPAIGN_STATUS
                    and meta["group"] == "TNM" and row["verified_attempt_count"] == 3
                    and row["best_solver_seed"] in table["campaign"]["solver_seeds"],
                    f"Invalid campaign reference classification or evidence: {instance_id}")
        else:
            require(row["reference_kind"] == "verified_optimum" and row["known_optimal"] is True
                    and row["verification_status"] == "verified",
                    f"Invalid published reference classification: {instance_id}")
        references[instance_id] = row

    require(reference_summary(references) == table["reference_kind_counts"] == ORIGIN_COUNTS,
            "Expected 59 published optima and 92 verified campaign reference tours.")
    return references


def build_table(protocol, published_path, campaign_dir, data_root):
    from audit_public_reference_candidates import audit_campaign

    audit_path = campaign_dir / "reference_audit.json"
    audit = audit_campaign(campaign_dir, published_path, data_root, protocol)
    require(read_json(audit_path) == audit, "Saved campaign audit differs from the independently recomputed audit.")
    require(audit["campaign"]["cutoff_seconds"] == 300
            and audit["verified_instances"] == ORIGIN_COUNTS[CAMPAIGN_KIND]
            and audit["verified_attempts"] == audit["campaign_attempts"] == 276,
            "Expected the complete 300s campaign with three verified tours for each of 92 instances.")

    ids = protocol["_splits"]["test"]
    manifest = protocol["_manifest"]
    candidates = {row["instance_id"]: row for row in audit["audited_candidates"]}
    with published_path.open(newline="", encoding="utf-8-sig") as handle:
        published_rows = [row for row in csv.DictReader(handle) if row["instance_id"] not in candidates]
    published = _reference_rows(published_rows, set(ids) - candidates.keys(),
                                {i: manifest[i]["edge_weight_type"] for i in ids}, final=True)

    rows = []
    for instance_id in ids:
        if instance_id in published:
            row = dict(published[instance_id], instance_sha256=manifest[instance_id]["instance_sha256"])
        else:
            candidate = candidates[instance_id]
            row = {"instance_id": instance_id, "instance_sha256": candidate["instance_sha256"],
                   "edge_weight_type": manifest[instance_id]["edge_weight_type"],
                   "reference_cost": candidate["reference_tour_cost"], "reference_kind": CAMPAIGN_KIND,
                   "reference_source": "public_reference_campaign/reference_candidates.json",
                   "verification_status": CAMPAIGN_STATUS, "known_optimal": False,
                   "verification_method": "Verified Hamiltonian permutation and recomputed rounded EUC_2D cost; "
                                          "minimum of three 300s base LKH runs, with ties resolved by seed.",
                   "best_solver_seed": candidate["best_solver_seed"],
                   "verified_attempt_count": candidate["verified_attempt_count"]}
        rows.append(row)

    counts = reference_summary({row["instance_id"]: row for row in rows})
    require(counts == ORIGIN_COUNTS, "Published and campaign reference counts differ from the frozen public split.")
    table = {"schema_version": TABLE_SCHEMA, "reference_rule": "reference-tour-v2", "policy": "C",
             "cutoff_seconds": 10, "protocol_sha256": protocol["_protocol_sha256"],
             "public_ids_sha256": json_hash(ids), "reference_kind_counts": counts,
             "evidence": {"working_reference_csv_sha256": audit["working_reference_sha256"],
                          "campaign_plan_file_sha256": audit["plan_file_sha256"],
                          "campaign_candidates_file_sha256": audit["candidates_file_sha256"],
                          "campaign_audit_file_sha256": file_hash(audit_path),
                          "campaign_lkh_binary_sha256": audit["binary_sha256"]},
             "campaign": audit["campaign"], "rows": rows}
    table["sha256"] = json_hash(table)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", type=Path, default=PUBLIC_ROOT / "public_reference_costs.csv")
    parser.add_argument("--campaign-dir", type=Path, default=PUBLIC_ROOT / "public_reference_campaign")
    parser.add_argument("--data-root", type=Path, default=ROOT / "cleaned_data")
    parser.add_argument("--output", type=Path, default=PUBLIC_ROOT / "public_reference_tours_v2.json")
    args = parser.parse_args()

    protocol = load_frozen_protocol()
    table = build_table(protocol, args.published, args.campaign_dir, args.data_root)
    if args.output.exists():
        require(read_json(args.output) == table, f"Existing reference-tour table differs: {args.output}")
    else:
        write_json(args.output, table, exclusive=True)
    references = load_public_references(protocol, args.output, "reference-tour-v2")
    print(f"Frozen reference-tour table for {len(references)} public instances: {args.output.resolve()}")
    print(f"Reference counts: {reference_summary(references)}")
    print(f"File SHA-256: {file_hash(args.output)}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"Reference-tour table failed: {exc}")
