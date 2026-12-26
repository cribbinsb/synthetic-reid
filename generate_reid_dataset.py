#!/usr/bin/env python3
"""Generate synthetic REID training grids with Gemini image generation."""

from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from reid_common import (
    ASPECT_RATIO,
    IMAGE_SIZE,
    INPUT_PRICE_PER_M,
    MODEL_NAME,
    OUTPUT_IMAGE_PRICE_PER_M,
    OUTPUT_TEXT_PRICE_PER_M,
    RESPONSE_MODALITIES,
    build_prompt,
    build_scenarios,
    build_subject,
    compute_costs,
    extract_usage_metadata,
    response_has_text,
    save_image_parts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic REID images with Gemini.")
    parser.add_argument("--num-images", type=int, default=1, help="Number of output images to generate.")
    parser.add_argument(
        "--subgrid",
        default="4x4",
        help="Grid layout in each generated image (example: 2x4 for 8 panels, 4x4 for 16).",
    )
    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        help=f"Gemini model name. Default: {MODEL_NAME}",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory to save generated images and metadata.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducibility.",
    )
    parser.add_argument(
        "--person",
        default=None,
        help='Fixed person description (example: "middle-aged black man").',
    )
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
        "--dry-run",
        action="store_true",
        help="Print generated prompts without calling the API.",
    )
    return parser.parse_args()


def build_generate_config() -> types.GenerateContentConfig:
    if not hasattr(types, "ImageConfig"):
        raise RuntimeError(
            "Installed google-genai package is too old: missing types.ImageConfig. "
            "Upgrade with `pip install -U google-genai`."
        )

    return types.GenerateContentConfig(
        response_modalities=RESPONSE_MODALITIES,
        image_config=types.ImageConfig(
            image_size=IMAGE_SIZE,
            aspect_ratio=ASPECT_RATIO,
        ),
    )


def main() -> None:
    args = parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key and not args.dry_run:
        raise RuntimeError("GEMINI_API_KEY is required (set environment variable).")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = genai.Client(api_key=api_key) if not args.dry_run else None

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / f"run-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    total_cost = 0.0
    generated_items: list[dict[str, Any]] = []

    for idx in range(args.num_images):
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

        item_record: dict[str, Any] = {
            "index": idx,
            "person": subject.identity,
            "identity_anchor": identity_anchor,
            "with_item": subject.with_item,
            "scenarios": scenes,
            "prompt": prompt,
        }

        if args.dry_run:
            print(f"\n--- DRY RUN PROMPT {idx} ---\n{prompt}\n")
            generated_items.append(item_record)
            continue

        response = client.models.generate_content(
            model=args.model,
            contents=prompt,
            config=build_generate_config(),
        )

        usage = extract_usage_metadata(response)
        has_text_output = response_has_text(response)
        costs = compute_costs(usage, has_text_output)
        total_cost += costs.total_cost_usd

        stem = run_dir / f"image-{run_id}-{idx:04d}"
        image_files = save_image_parts(response, stem)

        item_record.update(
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
        generated_items.append(item_record)

        print(
            f"[{idx + 1}/{args.num_images}] saved {len(image_files)} image part(s) "
            f"| input_tokens={costs.input_tokens} output_tokens={costs.output_tokens} "
            f"| estimated_cost_usd={costs.total_cost_usd:.6f}"
        )

    summary = {
        "model": args.model,
        "image_size": IMAGE_SIZE,
        "aspect_ratio": ASPECT_RATIO,
        "num_images_requested": args.num_images,
        "subgrid": args.subgrid,
        "pricing_usd_per_million_tokens": {
            "input": INPUT_PRICE_PER_M,
            "output_text": OUTPUT_TEXT_PRICE_PER_M,
            "output_image": OUTPUT_IMAGE_PRICE_PER_M,
        },
        "total_estimated_cost_usd": total_cost,
        "items": generated_items,
    }

    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nRun summary: {summary_path}")
    print(f"Total estimated cost (USD): {total_cost:.6f}")


if __name__ == "__main__":
    main()
