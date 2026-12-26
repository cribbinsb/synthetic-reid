#!/usr/bin/env python3
"""Generate synthetic REID images with Gemini Batch API (lower cost, async)."""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors

from reid_common import (
    ASPECT_RATIO,
    IMAGE_SIZE,
    INPUT_PRICE_PER_M,
    MODEL_NAME,
    OUTPUT_IMAGE_PRICE_PER_M,
    OUTPUT_TEXT_PRICE_PER_M,
    CostBreakdown,
    build_prompt,
    build_scenarios,
    build_subject,
    compute_costs,
    extract_usage_metadata,
    response_has_text,
    save_image_parts,
)


# Batch API pricing for gemini-3.1-flash-image-preview is 50% of standard.
BATCH_DISCOUNT_FACTOR = 0.5
RETRYABLE_HTTP_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic REID images using Gemini Batch API.")
    parser.add_argument("--num-images", type=int, default=10, help="Number of batch image requests.")
    parser.add_argument("--subgrid", default="4x4", help="Grid layout in each image (example: 2x4 or 4x4).")
    parser.add_argument("--model", default=MODEL_NAME, help=f"Gemini model name. Default: {MODEL_NAME}")
    parser.add_argument("--output-dir", default="outputs", help="Directory for run artifacts.")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed.")
    parser.add_argument("--person", default=None, help='Fixed person description (example: "middle-aged black man").')
    parser.add_argument(
        "--with-item",
        default=None,
        help='Optional fixed accessory/action (example: "with an umbrella"). Applied to half the panels.',
    )
    parser.add_argument(
        "--must-include-scenarios",
        nargs="*",
        default=[],
        help='Scenarios to force into prompt text (example: "a supermarket aisle" "a park at night with street lamps").',
    )
    parser.add_argument(
        "--poll-seconds",
        type=int,
        default=15,
        help="Polling interval for batch job status.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Create prompts + JSONL input file only (do not upload or run batch job).",
    )
    parser.add_argument(
        "--resume-batch-job",
        default=None,
        help='Resume/harvest an existing batch job (example: "batches/abc123").',
    )
    parser.add_argument(
        "--batch-input-file",
        default=None,
        help="Path to existing batch-input.jsonl used by --resume-batch-job.",
    )
    return parser.parse_args()


def batch_price(costs: CostBreakdown) -> CostBreakdown:
    return CostBreakdown(
        input_tokens=costs.input_tokens,
        output_tokens=costs.output_tokens,
        output_text_tokens=costs.output_text_tokens,
        output_image_tokens=costs.output_image_tokens,
        input_cost_usd=costs.input_cost_usd * BATCH_DISCOUNT_FACTOR,
        output_text_cost_usd=costs.output_text_cost_usd * BATCH_DISCOUNT_FACTOR,
        output_image_cost_usd=costs.output_image_cost_usd * BATCH_DISCOUNT_FACTOR,
    )


def job_state_name(job: Any) -> str:
    state = getattr(job, "state", None)
    if state is None:
        metadata = getattr(job, "metadata", None)
        if metadata is not None:
            state = getattr(metadata, "state", None) if not isinstance(metadata, dict) else metadata.get("state")
    if state is None:
        return "UNKNOWN"

    raw = str(getattr(state, "name", state))
    # Handles enum string forms like "JobState.JOB_STATE_RUNNING".
    normalized = raw.split(".")[-1]
    return normalized


def batch_stats_dict(job: Any) -> dict[str, int | None]:
    stats = getattr(job, "batch_stats", None) or getattr(job, "batchStats", None)
    if stats is None:
        metadata = getattr(job, "metadata", None)
        if metadata is not None:
            if isinstance(metadata, dict):
                stats = metadata.get("batchStats") or metadata.get("batch_stats")
            else:
                stats = getattr(metadata, "batchStats", None) or getattr(metadata, "batch_stats", None)
    if stats is None:
        return {"total": None, "ok": None, "failed": None, "pending": None}

    def _value(snake: str, camel: str) -> int | None:
        value = getattr(stats, snake, getattr(stats, camel, None))
        if value is None and isinstance(stats, dict):
            value = stats.get(snake, stats.get(camel))
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    return {
        "total": _value("request_count", "requestCount"),
        "ok": _value("successful_request_count", "successfulRequestCount"),
        "failed": _value("failed_request_count", "failedRequestCount"),
        "pending": _value("pending_request_count", "pendingRequestCount"),
    }


def _rest_batch_metadata(job_name: str, api_key: str) -> dict[str, Any] | None:
    """
    SDK objects occasionally omit batchStats/state details.
    Fallback to raw REST to get metadata.batchStats and metadata.state.
    """
    if not api_key:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/{job_name}"
    req = urllib.request.Request(url, headers={"x-goog-api-key": api_key})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
        return None
    md = payload.get("metadata")
    return md if isinstance(md, dict) else None


def _stats_from_metadata_dict(metadata: dict[str, Any] | None) -> dict[str, int | None]:
    if not metadata:
        return {"total": None, "ok": None, "failed": None, "pending": None}
    stats = metadata.get("batchStats") or metadata.get("batch_stats") or {}

    def _int_or_none(v: Any) -> int | None:
        if v is None:
            return None
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    total = _int_or_none(stats.get("requestCount", stats.get("request_count")))
    ok = _int_or_none(stats.get("successfulRequestCount", stats.get("successful_request_count")))
    failed = _int_or_none(stats.get("failedRequestCount", stats.get("failed_request_count")))
    pending = _int_or_none(stats.get("pendingRequestCount", stats.get("pending_request_count")))
    return {"total": total, "ok": ok, "failed": failed, "pending": pending}


def _is_retryable_google_error(exc: Exception) -> bool:
    """
    Return True for transient Google API failures that should be retried.
    """
    status_code = getattr(exc, "status_code", None)
    if status_code in RETRYABLE_HTTP_STATUS_CODES:
        return True

    # Some SDK exceptions may only expose status in message text.
    msg = str(exc).upper()
    retryable_markers = (
        "UNAVAILABLE",
        "DEADLINE_EXCEEDED",
        "RESOURCE_EXHAUSTED",
        "INTERNAL",
        "TIMED OUT",
        "TIMEOUT",
        "TOO MANY REQUESTS",
    )
    return any(marker in msg for marker in retryable_markers)


def _run_id_from_run_dir(run_dir: Path) -> str:
    name = run_dir.name
    if name.startswith("batch-run-"):
        return name[len("batch-run-") :]
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _load_generated_items_from_jsonl(requests_jsonl_path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for idx, line in enumerate(requests_jsonl_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        key = str(row.get("key") or f"request-{idx:06d}")
        prompt = ""
        request_obj = row.get("request")
        if isinstance(request_obj, dict):
            contents = request_obj.get("contents")
            if isinstance(contents, list) and contents:
                first_content = contents[0]
                if isinstance(first_content, dict):
                    parts = first_content.get("parts")
                    if isinstance(parts, list) and parts:
                        first_part = parts[0]
                        if isinstance(first_part, dict):
                            prompt = str(first_part.get("text") or "")
        items.append(
            {
                "index": idx,
                "key": key,
                "prompt": prompt,
            }
        )
    return items


def poll_batch_until_complete(
    *,
    client: genai.Client,
    batch_job_name: str,
    poll_seconds: int,
    api_key: str,
) -> Any:
    completed_states = {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
        "BATCH_STATE_SUCCEEDED",
        "BATCH_STATE_FAILED",
        "BATCH_STATE_CANCELLED",
        "BATCH_STATE_EXPIRED",
    }

    printed_rest_fallback_note = False
    consecutive_get_errors = 0
    max_consecutive_get_errors = 20
    last_batch_job = None
    while True:
        try:
            last_batch_job = client.batches.get(name=batch_job_name)
            consecutive_get_errors = 0
        except genai_errors.APIError as exc:
            if not _is_retryable_google_error(exc):
                raise
            consecutive_get_errors += 1
            if consecutive_get_errors > max_consecutive_get_errors:
                raise RuntimeError(
                    "Too many consecutive transient errors while polling batch job "
                    f"{batch_job_name} (last error: {exc})"
                ) from exc
            backoff_seconds = min(max(1, poll_seconds) * (2 ** (consecutive_get_errors - 1)), 120)
            print(
                "Transient error while polling batch status "
                f"(attempt {consecutive_get_errors}/{max_consecutive_get_errors}): {exc}. "
                f"Retrying in {backoff_seconds}s..."
            )
            time.sleep(backoff_seconds)
            continue

        state_name = job_state_name(last_batch_job)
        stats = batch_stats_dict(last_batch_job)

        # If SDK omitted stats, fall back to REST metadata.
        if stats["total"] is None:
            md = _rest_batch_metadata(batch_job_name, api_key)
            rest_stats = _stats_from_metadata_dict(md)
            if rest_stats["total"] is not None:
                stats = rest_stats
                if md and isinstance(md.get("state"), str):
                    state_name = str(md["state"])
                if not printed_rest_fallback_note:
                    print("Batch progress via REST metadata fallback (SDK did not expose batchStats).")
                    printed_rest_fallback_note = True

        if stats["total"] is not None:
            # Some API responses provide total+pending before ok/failed.
            if stats["ok"] is None and stats["failed"] is None and stats["pending"] is not None:
                done = max(0, stats["total"] - stats["pending"])
            else:
                done = (stats["ok"] or 0) + (stats["failed"] or 0)
            pct = int((done / stats["total"]) * 100) if stats["total"] else 0
            print(
                "Batch state: "
                f"{state_name} | done={done}/{stats['total']} ({pct}%) "
                f"(ok={stats['ok'] if stats['ok'] is not None else '-'}, "
                f"failed={stats['failed'] if stats['failed'] is not None else '-'}, "
                f"pending={stats['pending'] if stats['pending'] is not None else '-'})"
            )
        else:
            print(f"Batch state: {state_name}")
        if state_name in completed_states:
            break
        time.sleep(max(1, poll_seconds))

    return last_batch_job


def download_batch_output_with_progress(
    *,
    client: genai.Client,
    api_key: str,
    result_file_name: str,
    result_jsonl_path: Path,
) -> None:
    """
    Stream batch output to disk with progress updates and resume on transient failures.
    """
    normalized_name = (
        result_file_name[len("files/") :] if result_file_name.startswith("files/") else result_file_name
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/files/{normalized_name}:download?alt=media"
    max_retries = 12
    chunk_size = 4 * 1024 * 1024

    start = time.time()
    last_print = start
    total_bytes: int | None = None
    downloaded = result_jsonl_path.stat().st_size if result_jsonl_path.exists() else 0
    if downloaded > 0:
        print(f"Resuming partial download: {downloaded / 1024 / 1024 / 1024:.2f} GiB already on disk")

    for attempt in range(1, max_retries + 1):
        headers = {"x-goog-api-key": api_key}
        if downloaded > 0:
            headers["Range"] = f"bytes={downloaded}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                status_code = getattr(resp, "status", 200)
                content_range = resp.headers.get("Content-Range")
                content_length = resp.headers.get("Content-Length")

                if status_code == 200 and downloaded > 0:
                    # Server ignored range request; restart cleanly to avoid duplicate bytes.
                    print("Server did not honor byte-range resume; restarting download from 0.")
                    downloaded = 0
                    result_jsonl_path.unlink(missing_ok=True)
                    continue

                if content_range and "/" in content_range:
                    total_str = content_range.rsplit("/", 1)[-1].strip()
                    if total_str.isdigit():
                        total_bytes = int(total_str)
                elif content_length and content_length.isdigit() and downloaded == 0:
                    total_bytes = int(content_length)

                if total_bytes:
                    print(
                        "Downloading batch output (streaming): "
                        f"{total_bytes / 1024 / 1024 / 1024:.2f} GiB total"
                    )
                else:
                    print("Downloading batch output (streaming): size unknown")

                open_mode = "ab" if downloaded > 0 else "wb"
                with result_jsonl_path.open(open_mode) as out:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)

                        now = time.time()
                        if now - last_print >= 2:
                            elapsed = max(1e-6, now - start)
                            rate_mib_s = (downloaded / elapsed) / (1024 * 1024)
                            downloaded_gib = downloaded / 1024 / 1024 / 1024
                            if total_bytes:
                                pct = (downloaded / total_bytes) * 100
                                print(
                                    "Download progress: "
                                    f"{downloaded_gib:.2f} GiB / {total_bytes / 1024 / 1024 / 1024:.2f} GiB "
                                    f"({pct:.1f}%) at {rate_mib_s:.2f} MiB/s"
                                )
                            else:
                                print(f"Download progress: {downloaded_gib:.2f} GiB at {rate_mib_s:.2f} MiB/s")
                            last_print = now

                if total_bytes is None or downloaded >= total_bytes:
                    elapsed = max(1e-6, time.time() - start)
                    avg_rate_mib_s = (downloaded / elapsed) / (1024 * 1024)
                    print(
                        "Download complete: "
                        f"{downloaded / 1024 / 1024 / 1024:.2f} GiB in {elapsed:.1f}s "
                        f"(avg {avg_rate_mib_s:.2f} MiB/s)"
                    )
                    return
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and result_jsonl_path.exists():
                # Requested range not satisfiable usually means we've already got it all.
                print("Download appears complete (range beyond EOF).")
                return
            if exc.code not in RETRYABLE_HTTP_STATUS_CODES:
                raise
            retry_msg = str(exc)
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            retry_msg = str(exc)

        if attempt >= max_retries:
            raise RuntimeError(
                f"Failed downloading batch output after {max_retries} attempts. "
                f"Partial file kept at {result_jsonl_path} ({downloaded} bytes). "
                "Re-run the same command to resume."
            )
        backoff = min(120, 2**attempt)
        print(
            f"Streaming download interrupted ({retry_msg}). "
            f"Retry {attempt}/{max_retries} in {backoff}s from byte {downloaded}..."
        )
        time.sleep(backoff)


def build_batch_request_json(prompt: str) -> dict[str, Any]:
    # GenerateContentRequest object nested under "request" in JSONL lines.
    # Keep this minimal for maximum parser compatibility in Batch file mode.
    return {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {
                "aspectRatio": ASPECT_RATIO,
                "imageSize": IMAGE_SIZE,
            },
        },
    }


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key and not args.prepare_only:
        raise RuntimeError("GEMINI_API_KEY is required unless --prepare-only is set.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    is_resume_mode = bool(args.resume_batch_job)
    if is_resume_mode and not args.batch_input_file:
        raise RuntimeError("--batch-input-file is required when using --resume-batch-job.")

    if is_resume_mode:
        requests_jsonl_path = Path(args.batch_input_file).expanduser()
        if not requests_jsonl_path.exists():
            raise RuntimeError(f"Batch input file not found: {requests_jsonl_path}")
        run_dir = requests_jsonl_path.parent
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = _run_id_from_run_dir(run_dir)
        generated_items = _load_generated_items_from_jsonl(requests_jsonl_path)
        requested_count = len(generated_items)
        print(f"Loaded batch input file: {requests_jsonl_path}")
        print(f"Loaded requests: {requested_count}")
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = output_dir / f"batch-run-{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)

        requests_jsonl_path = run_dir / "batch-input.jsonl"
        generated_items = []

        with requests_jsonl_path.open("w", encoding="utf-8") as f:
            for idx in range(args.num_images):
                key = f"request-{idx:06d}"
                subject = build_subject(args.person, args.with_item)
                scenes = build_scenarios(args.must_include_scenarios)
                identity_anchor = f"RID-{run_id}-{idx:04d}"
                prompt = build_prompt(
                    person=subject.identity,
                    subgrid=args.subgrid,
                    scenarios=scenes,
                    with_item=subject.with_item,
                    identity_anchor=identity_anchor,
                )
                req_obj = {"key": key, "request": build_batch_request_json(prompt)}
                f.write(json.dumps(req_obj) + "\n")

                generated_items.append(
                    {
                        "index": idx,
                        "key": key,
                        "person": subject.identity,
                        "identity_anchor": identity_anchor,
                        "with_item": subject.with_item,
                        "scenarios": scenes,
                        "prompt": prompt,
                    }
                )

        requested_count = args.num_images
        print(f"Prepared batch input file: {requests_jsonl_path}")
        print(f"Prepared requests: {requested_count}")

    if args.prepare_only:
        summary = {
            "mode": "prepare_only",
            "model": args.model,
            "num_images_requested": args.num_images,
            "subgrid": args.subgrid,
            "image_size": IMAGE_SIZE,
            "aspect_ratio": ASPECT_RATIO,
            "batch_input_file": str(requests_jsonl_path),
            "items": generated_items,
        }
        summary_path = run_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Summary: {summary_path}")
        return

    client = genai.Client(api_key=api_key)

    if is_resume_mode:
        batch_job_name = str(args.resume_batch_job)
        print(f"Resuming batch job: {batch_job_name}")
    else:
        uploaded_file = client.files.upload(
            file=str(requests_jsonl_path),
            config={"display_name": f"synthetic-reid-{run_id}", "mime_type": "jsonl"},
        )
        print(f"Uploaded batch input file: {uploaded_file.name}")

        batch_job = client.batches.create(
            model=args.model,
            src=uploaded_file.name,
            config={"display_name": f"synthetic-reid-batch-{run_id}"},
        )
        batch_job_name = batch_job.name
        print(f"Created batch job: {batch_job_name}")

    batch_job = poll_batch_until_complete(
        client=client,
        batch_job_name=batch_job_name,
        poll_seconds=args.poll_seconds,
        api_key=api_key,
    )

    final_state = job_state_name(batch_job)
    if final_state not in {"JOB_STATE_SUCCEEDED", "BATCH_STATE_SUCCEEDED"}:
        error_value = getattr(batch_job, "error", None)
        raise RuntimeError(f"Batch job ended in state {final_state}. error={error_value}")

    if not getattr(getattr(batch_job, "dest", None), "file_name", None):
        raise RuntimeError("Batch job succeeded but no result file name was returned.")

    result_file_name = batch_job.dest.file_name
    print(f"Downloading result file: {result_file_name}")
    result_jsonl_path = run_dir / "batch-output.jsonl"
    download_batch_output_with_progress(
        client=client,
        api_key=api_key,
        result_file_name=result_file_name,
        result_jsonl_path=result_jsonl_path,
    )

    total_cost = 0.0
    success_count = 0
    error_count = 0

    by_key = {item["key"]: item for item in generated_items}
    response_index = 0
    with result_jsonl_path.open("r", encoding="utf-8") as result_f:
        for line in result_f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("key")
            item = by_key.get(key) if key else None
            if item is None:
                if response_index >= len(generated_items):
                    continue
                item = generated_items[response_index]
                response_index += 1

            if row.get("error"):
                item["error"] = row["error"]
                error_count += 1
                continue

            response = row.get("response")
            if not response:
                item["error"] = "No response field in batch output row."
                error_count += 1
                continue

            usage = extract_usage_metadata(response)
            has_text_output = response_has_text(response)
            standard_cost = compute_costs(usage, has_text_output)
            costs = batch_price(standard_cost)
            total_cost += costs.total_cost_usd

            stem = run_dir / f"image-{run_id}-{item['index']:04d}"
            image_files = save_image_parts(response, stem)
            item.update(
                {
                    "image_files": image_files,
                    "usage_metadata": usage,
                    "has_text_output": has_text_output,
                    "costs": {
                        "input_tokens": costs.input_tokens,
                        "output_tokens": costs.output_tokens,
                        "output_text_tokens": costs.output_text_tokens,
                        "output_image_tokens": costs.output_image_tokens,
                        "input_cost_usd": costs.input_cost_usd,
                        "output_text_cost_usd": costs.output_text_cost_usd,
                        "output_image_cost_usd": costs.output_image_cost_usd,
                        "total_cost_usd": costs.total_cost_usd,
                    },
                }
            )
            success_count += 1

    summary = {
        "mode": "batch",
        "model": args.model,
        "batch_job_name": batch_job.name,
        "batch_input_file": str(requests_jsonl_path),
        "batch_output_file": str(result_jsonl_path),
        "num_images_requested": requested_count,
        "num_successful": success_count,
        "num_failed": error_count,
        "subgrid": args.subgrid,
        "image_size": IMAGE_SIZE,
        "aspect_ratio": ASPECT_RATIO,
        "batch_discount_factor_applied": BATCH_DISCOUNT_FACTOR,
        "pricing_usd_per_million_tokens_standard": {
            "input": INPUT_PRICE_PER_M,
            "output_text": OUTPUT_TEXT_PRICE_PER_M,
            "output_image": OUTPUT_IMAGE_PRICE_PER_M,
        },
        "pricing_usd_per_million_tokens_batch_estimated": {
            "input": INPUT_PRICE_PER_M * BATCH_DISCOUNT_FACTOR,
            "output_text": OUTPUT_TEXT_PRICE_PER_M * BATCH_DISCOUNT_FACTOR,
            "output_image": OUTPUT_IMAGE_PRICE_PER_M * BATCH_DISCOUNT_FACTOR,
        },
        "total_estimated_cost_usd": total_cost,
        "items": generated_items,
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved output JSONL: {result_jsonl_path}")
    print(f"Run summary: {summary_path}")
    print(f"Successful: {success_count}, failed: {error_count}")
    print(f"Total estimated batch cost (USD): {total_cost:.6f}")


if __name__ == "__main__":
    main()
