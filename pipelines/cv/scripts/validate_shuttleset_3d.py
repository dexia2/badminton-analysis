#!/usr/bin/env python3
"""Schema validator and QA summary CLI for ShuttleSet-3D JSON files.

Validates single stroke records, JSON arrays of stroke records, wrapper
objects (``{"strokes": [...]}`` / ``{"records": [...]}``), or ``.jsonl`` files
against ``docs/schema/shuttleset_3d_schema.json`` (JSON Schema Draft 2020-12).

Uses ``jsonschema.Draft202012Validator`` when installed, and transparently falls
back to a zero-dependency Python stdlib validator covering all Draft 2020-12
keywords used in ``shuttleset_3d_schema.json``.

Example usage:
    python3 validate_shuttleset_3d.py \\
        --input data/exports/LD_2012_OG_F_shuttleset_3d.json \\
        --schema docs/schema/shuttleset_3d_schema.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("validate_shuttleset_3d")

DEFAULT_SCHEMA_REL = Path("docs/schema/shuttleset_3d_schema.json")


def _resolve_default_schema() -> Path:
    """Locate docs/schema/shuttleset_3d_schema.json relative to repo root or CWD."""
    script_repo_root = Path(__file__).resolve().parents[3]
    candidate = script_repo_root / DEFAULT_SCHEMA_REL
    if candidate.exists():
        return candidate
    return DEFAULT_SCHEMA_REL


def _json_type_matches(value: Any, expected_type: str) -> bool:
    """Check JSON Schema primitive type (noting bool is a subclass of int in Python)."""
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def _resolve_ref(ref: str, root_schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve an internal JSON Pointer ref like '#/$defs/vec3_m'."""
    if not ref.startswith("#/"):
        raise ValueError(f"Unsupported external $ref in stdlib fallback: {ref}")
    node: Any = root_schema
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"Unresolvable $ref: {ref}")
        node = node[part]
    if not isinstance(node, dict):
        raise ValueError(f"$ref did not resolve to schema object: {ref}")
    return node


def _validate_stdlib_node(
    instance: Any,
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    path: str,
) -> list[str]:
    """Validate an instance against a Draft 2020-12 schema subset using stdlib only."""
    errors: list[str] = []

    if "$ref" in schema:
        target = _resolve_ref(schema["$ref"], root_schema)
        errors.extend(_validate_stdlib_node(instance, target, root_schema, path))

    if "oneOf" in schema:
        subschemas = schema["oneOf"]
        matches = 0
        sub_err_samples: list[str] = []
        for sub in subschemas:
            sub_errs = _validate_stdlib_node(instance, sub, root_schema, path)
            if not sub_errs:
                matches += 1
            elif sub_errs:
                sub_err_samples.append(sub_errs[0])
        if matches != 1:
            errors.append(
                f"{path}: expected exactly 1 matching schema in oneOf, matched {matches}"
                + (f" ({sub_err_samples[0]})" if matches == 0 and sub_err_samples else "")
            )
            return errors

    if "type" in schema:
        allowed = schema["type"]
        allowed_list = [allowed] if isinstance(allowed, str) else list(allowed)
        if not any(_json_type_matches(instance, t) for t in allowed_list):
            errors.append(
                f"{path}: type mismatch (got {type(instance).__name__}, expected {allowed_list})"
            )
            return errors

    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in allowed enum")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            errors.append(
                f"{path}: string length {len(instance)} < minLength {schema['minLength']}"
            )

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: value {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: value {instance} > maximum {schema['maximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            errors.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            errors.append(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        if schema.get("uniqueItems"):
            seen: list[str] = []
            for item in instance:
                key = json.dumps(item, sort_keys=True, ensure_ascii=False)
                if key in seen:
                    errors.append(f"{path}: duplicate item {item!r} violates uniqueItems")
                    break
                seen.append(key)
        if "prefixItems" in schema:
            for idx, item_schema in enumerate(schema["prefixItems"]):
                if idx < len(instance):
                    errors.extend(
                        _validate_stdlib_node(
                            instance[idx], item_schema, root_schema, f"{path}[{idx}]"
                        )
                    )
        if "items" in schema and isinstance(schema["items"], dict):
            start_idx = len(schema.get("prefixItems", []))
            for idx in range(start_idx, len(instance)):
                errors.extend(
                    _validate_stdlib_node(
                        instance[idx], schema["items"], root_schema, f"{path}[{idx}]"
                    )
                )

    if isinstance(instance, dict):
        props = schema.get("properties", {})
        for req_key in schema.get("required", []):
            if req_key not in instance:
                errors.append(f"{path}: missing required property '{req_key}'")
        if schema.get("additionalProperties") is False:
            for key in instance:
                if key not in props:
                    errors.append(f"{path}: unexpected additional property '{key}'")
        for key, val in instance.items():
            if key in props:
                errors.extend(
                    _validate_stdlib_node(val, props[key], root_schema, f"{path}.{key}")
                )

    return errors


def build_validator(schema: dict[str, Any], force_stdlib: bool) -> tuple[str, Any]:
    """Return (backend_name, validate_fn(record) -> list[str])."""
    if not force_stdlib:
        try:
            from jsonschema import Draft202012Validator  # type: ignore[import-not-found]

            validator = Draft202012Validator(schema)

            def _validate_jsonschema(record: Any) -> list[str]:
                errs = sorted(validator.iter_errors(record), key=lambda e: list(e.path))
                formatted: list[str] = []
                for err in errs:
                    loc = "$." + ".".join(str(p) for p in err.path) if err.path else "$"
                    formatted.append(f"{loc}: {err.message}")
                return formatted

            return "jsonschema (Draft 2020-12)", _validate_jsonschema
        except ImportError:
            LOGGER.debug("jsonschema not installed; falling back to stdlib validator.")

    def _validate_stdlib(record: Any) -> list[str]:
        return _validate_stdlib_node(record, schema, schema, "$")

    return "stdlib-fallback", _validate_stdlib


def load_stroke_records(input_path: Path) -> list[tuple[str, int, Any]]:
    """Load stroke records from a JSON/JSONL file or directory.

    Returns a list of ``(source_file, record_index, record_obj)``.
    """
    files: list[Path]
    if input_path.is_file():
        files = [input_path]
    elif input_path.is_dir():
        files = sorted(
            p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in {".json", ".jsonl"}
        )
    else:
        raise FileNotFoundError(f"Input path not found: {input_path}")

    records: list[tuple[str, int, Any]] = []
    for path in files:
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                for line_idx, line in enumerate(fh):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    records.append((str(path), line_idx, json.loads(stripped)))
            continue

        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        if isinstance(data, list):
            for idx, item in enumerate(data):
                records.append((str(path), idx, item))
        elif isinstance(data, dict):
            if isinstance(data.get("strokes"), list):
                for idx, item in enumerate(data["strokes"]):
                    records.append((str(path), idx, item))
            elif isinstance(data.get("records"), list):
                for idx, item in enumerate(data["records"]):
                    records.append((str(path), idx, item))
            else:
                records.append((str(path), 0, data))
        else:
            records.append((str(path), 0, data))

    return records


def summarize_records(
    records: list[tuple[str, int, Any]],
    invalid_indices: set[int],
) -> dict[str, Any]:
    """Compute concise QA statistics across loaded ShuttleSet-3D stroke records."""
    matches: Counter[str] = Counter()
    rallies: set[tuple[str, Any, Any]] = set()
    stroke_types: Counter[str] = Counter()
    review_statuses: Counter[str] = Counter()
    qa_flag_counts: Counter[str] = Counter()
    era_tag_counts: Counter[str] = Counter()
    anomaly_scores: list[float] = []
    drag_residuals: list[float] = []
    missing_hit_pos = 0
    missing_smpl_ref = 0

    for idx, (_, _, rec) in enumerate(records):
        if not isinstance(rec, dict):
            continue
        match_id = str(rec.get("match_id") or "unknown")
        matches[match_id] += 1
        rallies.add((match_id, rec.get("set_id"), rec.get("rally_id")))

        if isinstance(rec.get("stroke_type"), str):
            stroke_types[rec["stroke_type"]] += 1

        for tag in rec.get("era_tags") or []:
            if isinstance(tag, str):
                era_tag_counts[tag] += 1

        qa = rec.get("qa_flags")
        if isinstance(qa, dict):
            if isinstance(qa.get("review_status"), str):
                review_statuses[qa["review_status"]] += 1
            score = qa.get("anomaly_score")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                anomaly_scores.append(float(score))
            for flg in qa.get("flags") or []:
                if isinstance(flg, str):
                    qa_flag_counts[flg] += 1

        phys = rec.get("shuttle_physics_3d")
        if isinstance(phys, dict):
            if phys.get("hit_pos_3d") is None:
                missing_hit_pos += 1
            res = phys.get("drag_residual_m")
            if isinstance(res, (int, float)) and not isinstance(res, bool):
                drag_residuals.append(float(res))

        kin = rec.get("player_kinematics_3d")
        if isinstance(kin, dict) and kin.get("smpl_frame_ref") is None:
            missing_smpl_ref += 1

    total = len(records)
    return {
        "total_records": total,
        "valid_records": total - len(invalid_indices),
        "invalid_records": len(invalid_indices),
        "unique_matches": len(matches),
        "matches": dict(matches),
        "unique_rallies": len(rallies),
        "stroke_type_counts": dict(stroke_types.most_common()),
        "review_status_counts": dict(review_statuses),
        "qa_flag_counts": dict(qa_flag_counts.most_common()),
        "era_tag_counts": dict(era_tag_counts.most_common()),
        "mean_anomaly_score": round(statistics.fmean(anomaly_scores), 4) if anomaly_scores else None,
        "max_anomaly_score": round(max(anomaly_scores), 4) if anomaly_scores else None,
        "mean_drag_residual_m": round(statistics.fmean(drag_residuals), 4) if drag_residuals else None,
        "max_drag_residual_m": round(max(drag_residuals), 4) if drag_residuals else None,
        "missing_hit_pos_3d_count": missing_hit_pos,
        "missing_smpl_ref_count": missing_smpl_ref,
    }


def print_summary(
    backend: str,
    schema_path: Path,
    input_path: Path,
    summary: dict[str, Any],
    error_entries: list[dict[str, Any]],
    max_errors: int,
) -> None:
    """Print a concise human-readable validation and QA summary."""
    status = "PASS" if summary["invalid_records"] == 0 and summary["total_records"] > 0 else "FAIL"
    print(f"=== ShuttleSet-3D Validation [{status}] ===")
    print(f"Backend      : {backend}")
    print(f"Schema       : {schema_path}")
    print(f"Input        : {input_path}")
    print(
        f"Records      : {summary['valid_records']}/{summary['total_records']} valid "
        f"({summary['invalid_records']} invalid) | Matches: {summary['unique_matches']} "
        f"| Rallies: {summary['unique_rallies']}"
    )
    print(f"QA Status    : {summary['review_status_counts']}")
    if summary["mean_anomaly_score"] is not None:
        print(
            f"Anomaly Score: mean={summary['mean_anomaly_score']:.4f}, "
            f"max={summary['max_anomaly_score']:.4f}"
        )
    if summary["mean_drag_residual_m"] is not None:
        print(
            f"Drag Residual: mean={summary['mean_drag_residual_m']:.4f} m, "
            f"max={summary['max_drag_residual_m']:.4f} m"
        )
    print(
        f"3D Coverage  : missing_hit_pos_3d={summary['missing_hit_pos_3d_count']}, "
        f"missing_smpl_ref={summary['missing_smpl_ref_count']}"
    )
    top_strokes = list(summary["stroke_type_counts"].items())[:6]
    if top_strokes:
        print("Top Strokes  : " + ", ".join(f"{k}={v}" for k, v in top_strokes))
    if summary["qa_flag_counts"]:
        print("QA Flags     : " + ", ".join(f"{k}={v}" for k, v in summary["qa_flag_counts"].items()))

    if error_entries:
        print(f"\nValidation Errors (showing up to {max_errors} of {len(error_entries)}):")
        for item in error_entries[:max_errors]:
            print(f"  - [{item['source_file']}#{item['record_index']}] {item['error']}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate ShuttleSet-3D JSON records against shuttleset_3d_schema.json."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a ShuttleSet-3D JSON/JSONL file or directory.",
    )
    parser.add_argument(
        "--schema",
        default=str(_resolve_default_schema()),
        help="Path to shuttleset_3d_schema.json.",
    )
    parser.add_argument(
        "--force-stdlib",
        action="store_true",
        help="Force the built-in stdlib validator even if jsonschema is installed.",
    )
    parser.add_argument(
        "--report-json",
        default=None,
        help="Optional output path to save validation report and QA summary as JSON.",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=20,
        help="Maximum validation errors to print (default: 20).",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Exit with code 0 if the input contains zero records.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    schema_path = Path(args.schema)
    input_path = Path(args.input)
    if not schema_path.exists():
        LOGGER.error("Schema file not found: %s", schema_path)
        return 2

    with schema_path.open("r", encoding="utf-8") as fh:
        schema = json.load(fh)

    backend, validate_fn = build_validator(schema, force_stdlib=args.force_stdlib)
    records = load_stroke_records(input_path)

    error_entries: list[dict[str, Any]] = []
    invalid_indices: set[int] = set()
    for global_idx, (src, rec_idx, rec) in enumerate(records):
        errs = validate_fn(rec)
        if errs:
            invalid_indices.add(global_idx)
            for err in errs:
                error_entries.append(
                    {
                        "source_file": src,
                        "record_index": rec_idx,
                        "error": err,
                    }
                )

    summary = summarize_records(records, invalid_indices)
    print_summary(backend, schema_path, input_path, summary, error_entries, args.max_errors)

    if args.report_json:
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "backend": backend,
            "schema_path": str(schema_path),
            "input_path": str(input_path),
            "passed": summary["invalid_records"] == 0 and (summary["total_records"] > 0 or args.allow_empty),
            "summary": summary,
            "errors": error_entries,
        }
        with report_path.open("w", encoding="utf-8") as fh:
            json.dump(report_payload, fh, ensure_ascii=False, indent=2)

    if summary["total_records"] == 0 and not args.allow_empty:
        LOGGER.error("No stroke records found in %s", input_path)
        return 1
    return 0 if summary["invalid_records"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
