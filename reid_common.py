"""Shared helpers for synthetic REID generation scripts."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# Official pricing reference (Gemini API pricing page, Apr 2026):
# - Input: $0.50 / 1M tokens (text/image input)
# - Output text/thinking: $3.00 / 1M tokens
# - Output images: $60.00 / 1M tokens
INPUT_PRICE_PER_M = 0.50
OUTPUT_TEXT_PRICE_PER_M = 3.00
OUTPUT_IMAGE_PRICE_PER_M = 60.00

IMAGE_SIZE = "1K"  # 1024 x 1024
ASPECT_RATIO = "1:1"
MODEL_NAME = "gemini-3.1-flash-image-preview"
RESPONSE_MODALITIES = ["Image"]  # Official docs casing

AGES = ["young adult", "teenager", "adult", "middle-aged", "elderly"]
RACES = [
    "white",
    "black",
    "east asian",
    "south asian",
    "middle eastern",
    "latino",
    "mixed-race",
]
SEXES = ["man", "woman"]
WITH_ITEMS = [
    "with a backpack",
    "with a shoulder bag",
    "carrying shopping bags",
    "wearing glasses",
    "with a baseball cap",
    "with a beanie",
    "with a hooded jacket",
    "with a face mask",
    "with an umbrella",
    "holding a smartphone",
]
SCENARIOS = [
    "a busy supermarket aisle, indoor, high person density, bright retail lighting",
    "a grocery store checkout area, indoor, high person density, bright retail lighting",
    "a convenience store interior, indoor, medium person density, bright retail lighting",
    "a pharmacy aisle, indoor, low person density, bright retail lighting",
    "a department store entrance, indoor, medium person density, bright retail lighting",
    "a clothing store interior, indoor, medium person density, bright retail lighting",
    "a shopping mall corridor, indoor, high person density, bright retail lighting",
    "a mall food court, indoor, high person density, mixed indoor lighting",
    "an electronics store showroom, indoor, medium person density, bright retail lighting",
    "a warehouse retail store, indoor, medium person density, bright retail lighting",

    "a public park during daytime, outdoor, medium person density, natural daylight",
    "a park at night with street lamps, outdoor, low person density, night street lighting",
    "a residential courtyard, outdoor, low person density, natural daylight",
    "a playground in a housing estate, outdoor, medium person density, natural daylight",
    "a university campus walkway, outdoor, medium person density, natural daylight",
    "a school entrance area, outdoor, medium person density, natural daylight",
    "a sports ground perimeter, outdoor, medium person density, overcast daylight",
    "a pedestrian city street, outdoor, high person density, natural daylight",
    "a public square with light foot traffic, outdoor, low person density, natural daylight",
    "a riverside walkway, outdoor, low person density, overcast daylight",

    "an office lobby, indoor, medium person density, bright office lighting",
    "a busy office, indoor, medium person density, bright office lighting",
    "an office corridor, indoor, low person density, bright office lighting",
    "an office reception area, indoor, medium person density, bright office lighting",
    "a coworking space, indoor, medium person density, bright office lighting",
    "a conference venue lobby, indoor, high person density, mixed indoor lighting",
    "a hotel lobby, indoor, medium person density, warm indoor lighting",
    "a hospital waiting area, indoor, medium person density, bright clinical lighting",
    "a clinic reception area, indoor, low person density, bright clinical lighting",
    "a government building entrance, indoor, medium person density, neutral indoor lighting",

    "a subway station platform, indoor, high person density, mixed transit lighting",
    "a subway station concourse, indoor, high person density, mixed transit lighting",
    "a train station concourse, indoor, high person density, mixed transit lighting",
    "a train platform during daytime, outdoor, medium person density, natural daylight",
    "a bus stop at dusk, outdoor, low person density, dusk lighting",
    "a bus terminal waiting area, indoor, medium person density, mixed transit lighting",
    "inside a city bus, indoor, medium person density, mixed transit lighting",
    "inside a commuter train carriage, indoor, medium person density, mixed transit lighting",
    "an airport check-in area, indoor, high person density, bright terminal lighting",
    "a busy airport terminal, indoor, high person density, bright terminal lighting",
    "an airport security queue, indoor, high person density, bright terminal lighting",
    "an airport boarding gate area, indoor, medium person density, bright terminal lighting",

    "a multi-level parking garage, indoor, low person density, dim artificial lighting",
    "an underground car park entrance, indoor, low person density, dim artificial lighting",
    "a petrol station forecourt, outdoor, low person density, mixed artificial lighting",
    "a city street at night with neon and warm lights, outdoor, medium person density, mixed night lighting",
    "a city street during rush hour, outdoor, high person density, natural daylight",
    "a narrow alleyway at night, outdoor, low person density, low light",
    "a commercial high street on a cloudy day, outdoor, medium person density, overcast daylight",
    "a residential street in the early morning, outdoor, low person density, soft daylight",
    "a crosswalk at an urban intersection, outdoor, medium person density, natural daylight",
    "a sidewalk outside retail shops, outdoor, medium person density, natural daylight",

    "outside a cafe with outdoor seating, outdoor, medium person density, natural daylight",
    "outside a restaurant on a busy street, outdoor, high person density, mixed lighting",
    "an outdoor market, outdoor, high person density, natural daylight",
    "a covered market hall, indoor, high person density, mixed indoor lighting",
    "a festival walkway with stalls, outdoor, high person density, mixed lighting",
    "a stadium concourse, indoor, high person density, mixed indoor lighting",
    "an exhibition hall, indoor, medium person density, bright indoor lighting",
    "a museum entrance hall, indoor, medium person density, soft indoor lighting",
    "a library entrance area, indoor, low person density, soft indoor lighting",
]

HAIR_STYLES = [
    "short curly hair",
    "short straight hair",
    "wavy medium hair",
    "buzz cut",
    "close-cropped hair",
    "shaved head",
    "shoulder-length straight hair",
    "shoulder-length curly hair",
    "tight coiled hair",
]

FACIAL_HAIR = [
    "clean-shaven",
    "light stubble",
    "short boxed beard",
    "goatee",
    "mustache",
]

SHOE_TYPES = [
    "running shoes",
    "casual sneakers",
    "leather shoes",
    "hiking shoes",
]

# Weighted style/color pools to keep diversity broad but realistic.
NEUTRAL_COLORS = [
    "black",
    "charcoal",
    "gray",
    "navy",
    "dark blue",
    "olive",
    "brown",
    "beige",
    "khaki",
    "white",
    "cream",
]

# Keep accents, but avoid overproducing orange-like tones.
ACCENT_COLORS = [
    "maroon",
    "burgundy",
    "teal",
    "emerald",
    "purple",
    "lavender",
    "pink",
    "red",
]

COLOR_WEIGHTS = {
    "black": 18,
    "charcoal": 12,
    "gray": 11,
    "navy": 11,
    "dark blue": 10,
    "olive": 8,
    "brown": 7,
    "beige": 7,
    "khaki": 7,
    "white": 6,
    "cream": 5,
    "maroon": 4,
    "burgundy": 3,
    "teal": 3,
    "emerald": 2,
    "purple": 2,
    "lavender": 2,
    "pink": 1,
    "red": 2,
}

WOMEN_TOP_GARMENTS = [
    "blouse",
    "knit sweater",
    "cardigan",
    "zip hoodie",
    "pullover hoodie",
    "denim jacket",
    "light bomber jacket",
    "button-down shirt",
    "t-shirt",
    "long-sleeve top",
    "tank top",
    "crop top",
    "oversized shirt",
    "light cardigan jacket",
    "rain jacket",
    "trench coat",
    "puffer jacket",
    "fleece jacket",
]

MEN_TOP_GARMENTS = [
    "t-shirt",
    "long-sleeve t-shirt",
    "polo shirt",
    "crew-neck sweatshirt",
    "zip hoodie",
    "pullover hoodie",
    "denim jacket",
    "light bomber jacket",
    "button-down shirt",
    "flannel shirt",
    "henley shirt",
    "track jacket",
    "gilet vest",
    "rain jacket",
    "puffer jacket",
    "fleece jacket",
]

WOMEN_BOTTOM_STYLES = [
    ("jeans", 30),
    ("trousers", 20),
    ("chinos", 8),
    ("cargo trousers", 6),
    ("leggings", 10),
    ("joggers", 5),
    ("shorts", 4),
    ("denim shorts", 3),
    ("ankle-length skirt", 5),
    ("midi skirt", 3),
    ("maxi skirt", 2),
    ("casual dress", 3),
    ("long-sleeve dress", 1),
]

MEN_BOTTOM_STYLES = [
    ("jeans", 35),
    ("trousers", 22),
    ("chinos", 15),
    ("cargo trousers", 8),
    ("shorts", 8),
    ("denim shorts", 3),
    ("track pants", 5),
    ("joggers", 4),
]

UNIFORM_ROLES = [
    "police officer",
    "traffic police officer",
    "security guard",
    "construction worker",
    "shop worker",
    "firefighter",
    "paramedic",
    "chef",
    "nurse",
    "delivery driver",
    "cleaner",
]

UNIFORM_KITS = {
    "police officer": [
        "dark navy police shirt with badge patch",
        "dark navy tactical trousers",
        "black duty boots",
    ],
    "traffic police officer": [
        "white traffic police shirt with reflective vest",
        "dark navy uniform trousers",
        "black boots",
    ],
    "security guard": [
        "black security uniform shirt with shoulder epaulets",
        "black uniform trousers",
        "black duty shoes",
    ],
    "construction worker": [
        "high-visibility safety vest",
        "hard hat",
        "steel-toe boots",
    ],
    "shop worker": [
        "branded polo shirt or apron",
        "black or khaki trousers",
        "comfortable work shoes",
    ],
    "firefighter": [
        "fire-resistant turnout jacket with reflective stripes",
        "matching turnout trousers",
        "heavy-duty fire boots",
    ],
    "paramedic": [
        "green or blue paramedic uniform shirt",
        "matching cargo trousers with reflective elements",
        "black boots",
    ],
    "chef": [
        "white chef jacket",
        "checkered chef trousers",
        "non-slip kitchen shoes",
    ],
    "nurse": [
        "medical scrubs top",
        "medical scrubs trousers",
        "comfortable closed-toe shoes",
    ],
    "delivery driver": [
        "branded delivery jacket or polo shirt",
        "dark trousers or shorts",
        "comfortable trainers",
    ],
    "cleaner": [
        "lightweight work shirt or polo",
        "durable trousers",
        "non-slip shoes",
    ],
}

FACE_SHAPES = [
    "oval face",
    "round face",
    "square face",
    "heart-shaped face",
    "long face",
    "diamond-shaped face",
]

JAWLINES = [
    "soft jawline",
    "defined jawline",
    "broad jawline",
    "narrow jawline",
]

NOSE_PROFILES = [
    "straight nose bridge",
    "slightly wide nose",
    "narrow nose",
    "rounded nose tip",
    "prominent nose bridge",
]

EYE_PROFILES = [
    "almond-shaped eyes",
    "round eyes",
    "deep-set eyes",
    "slightly hooded eyes",
    "wide-set eyes",
    "close-set eyes",
]

EYEBROW_PROFILES = [
    "thick eyebrows",
    "medium eyebrows",
    "arched eyebrows",
    "straight eyebrows",
]

DISTINGUISHING_MARKS = [
    "faint cheek scar",
    "small forehead mole",
    "subtle under-eye lines",
    "light freckles",
    "slight smile lines",
    "no obvious facial marks",
]

BODY_BUILDS = [
    ("slim build", 20),
    ("average build", 46),
    ("athletic build", 18),
    ("stocky build", 8),
    ("heavyset build", 8),
]


@dataclass
class CostBreakdown:
    input_tokens: int
    output_tokens: int
    output_text_tokens: int
    output_image_tokens: int
    input_cost_usd: float
    output_text_cost_usd: float
    output_image_cost_usd: float

    @property
    def total_cost_usd(self) -> float:
        return self.input_cost_usd + self.output_text_cost_usd + self.output_image_cost_usd


@dataclass
class SubjectSpec:
    identity: str
    with_item: str | None


def parse_subgrid(subgrid: str) -> tuple[int, int]:
    try:
        rows_str, cols_str = subgrid.lower().split("x")
        rows, cols = int(rows_str), int(cols_str)
    except Exception as exc:
        raise ValueError(f"Invalid --subgrid value '{subgrid}'. Use format ROWSxCOLS, e.g. 2x4 or 4x4.") from exc

    if rows <= 0 or cols <= 0:
        raise ValueError(f"Invalid --subgrid value '{subgrid}'. Rows and cols must be positive.")
    return rows, cols


def build_random_subject() -> SubjectSpec:
    def weighted_pick(weighted_items: list[tuple[str, int]]) -> str:
        values = [v for v, _ in weighted_items]
        weights = [w for _, w in weighted_items]
        return random.choices(values, weights=weights, k=1)[0]

    def pick_color() -> str:
        # Weighted color distribution reduces repeated/overrepresented hues.
        color_pool = list(COLOR_WEIGHTS.keys())
        weights = [COLOR_WEIGHTS[c] for c in color_pool]
        return random.choices(color_pool, weights=weights, k=1)[0]

    age = random.choice(AGES)
    race = random.choice(RACES)
    sex = random.choice(SEXES)
    body_build = weighted_pick(BODY_BUILDS)
    hair = random.choice(HAIR_STYLES)
    face_shape = random.choice(FACE_SHAPES)
    jawline = random.choice(JAWLINES)
    nose = random.choice(NOSE_PROFILES)
    eyes = random.choice(EYE_PROFILES)
    brows = random.choice(EYEBROW_PROFILES)
    mark = random.choice(DISTINGUISHING_MARKS)
    # Keep uniform identities present but minority to avoid overrepresenting them.
    use_uniform = random.random() < 0.12

    if use_uniform:
        role = random.choice(UNIFORM_ROLES)
        kit_top, kit_bottom, kit_shoes = UNIFORM_KITS[role]
        outfit_desc = f"wearing a {kit_top}, {kit_bottom}, and {kit_shoes}"
    else:
        top_garment = random.choice(WOMEN_TOP_GARMENTS if sex == "woman" else MEN_TOP_GARMENTS)
        top = f"{pick_color()} {top_garment}"

        bottom_style = weighted_pick(WOMEN_BOTTOM_STYLES if sex == "woman" else MEN_BOTTOM_STYLES)
        bottom = f"{pick_color()} {bottom_style}"
        shoes = f"{random.choice(NEUTRAL_COLORS)} {random.choice(SHOE_TYPES)}"
        outfit_desc = f"wearing a {top}, {bottom}, and {shoes}"
    # "with" attribute is active only half the time.
    with_item = random.choice(WITH_ITEMS) if random.random() < 0.5 else None
    facial_hair = f", {random.choice(FACIAL_HAIR)}" if sex == "man" else ""
    identity = (
        f"{age} {race} {sex} with {body_build}, {hair}{facial_hair}, {face_shape}, {jawline}, {nose}, {eyes}, {brows}, {mark}, "
        f"{outfit_desc}"
    )
    return SubjectSpec(identity=identity, with_item=with_item)


def build_subject(person: str | None, with_item: str | None) -> SubjectSpec:
    if person:
        return SubjectSpec(identity=person, with_item=with_item)
    return build_random_subject()


def build_scenarios(must_include: list[str], max_count: int = 6) -> list[str]:
    normalized_required = [s.strip() for s in must_include if s.strip()]
    chosen = list(dict.fromkeys(normalized_required))
    remaining = [s for s in SCENARIOS if s not in chosen]
    random.shuffle(remaining)
    needed = max(0, max_count - len(chosen))
    chosen.extend(remaining[:needed])
    return chosen


def build_prompt(
    person: str,
    subgrid: str,
    scenarios: list[str],
    with_item: str | None,
    identity_anchor: str | None = None,
) -> str:
    rows, cols = parse_subgrid(subgrid)
    panel_count = rows * cols
    with_item_panels = panel_count // 2
    max_frontal = max(1, panel_count // 4)
    min_side = max(2, panel_count // 4)
    min_back = max(1, panel_count // 8)
    accessory_block = ""
    if with_item:
        accessory_block = f"""
Accessory balance requirement:
- The person should be "{with_item}" in exactly {with_item_panels} of the {panel_count} panels.
- In the remaining {panel_count - with_item_panels} panels, the same person/outfit appears without that item/action.
""".rstrip()

    return f"""
Generate one photorealistic REID training image at 1024x1024.

Layout requirements:
- The output must be a {subgrid} grid collage (equal-sized panels) inside this single square image.
- Every panel shows THE SAME person with THE SAME clothes, same body shape, and same identity.
- The focus person is centered in every panel.

Person identity:
- {person}
- Keep clothing and face identity strictly consistent in all panels.
{"- Identity anchor token for this person: " + identity_anchor if identity_anchor else ""}
- Keep all specified facial geometry traits fixed: face shape, jawline, nose profile, eye shape/spacing, eyebrow shape, and distinguishing marks.
- Keep the specified body build fixed across all panels (do not change body proportions).
- Do not use a generic/template face; render the person with the exact specified facial traits.
{accessory_block}

Variation requirements across panels:
- Different realistic camera viewpoints, body poses, orientations, and motion states (standing, walking, turning).
- Camera perspective mix: panels must be a mix of eye-level body-worn camera views, and high-angle CCTV-like views from elevated corners/ceilings.
- Orientation mix (strict): frontal-facing views in at most {max_frontal} of {panel_count} panels.
- Orientation mix (strict): include at least {min_side} side-profile/three-quarter views and at least {min_back} back-facing views.
- Prefer natural walking/turning captures over posed portrait-style frontal shots.
- Different lighting and weather conditions.
- You must include realistic occlusions in several panels (other people crossing, partial object occlusion).
- Include background crowd diversity where realistic.

Scenario coverage:
- Use a diverse subset of these scenes across the panels: {", ".join(scenarios)}.

Quality constraints:
- Photorealistic street-surveillance style; natural skin texture and fabric details.
- Absolute text ban: no visible text anywhere in the image (no overlays, no captions, no panel numbering, no logos, no watermarks, no readable signs, no readable product labels, no readable clothing text).
- If any text appears in any panel, regenerate the full collage until all panels are text-free.
- Color balance: keep apparel colors mostly neutral with varied but subtle accents.
- Keep the main person fully visible in at least half of the panels.
- Do not change identity or outfit.
""".strip()


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    return {}


def _get_value(obj: Any, snake: str, camel: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(snake, obj.get(camel))
    return getattr(obj, snake, getattr(obj, camel, None))


def extract_usage_metadata(response: Any) -> dict[str, Any]:
    usage = _get_value(response, "usage_metadata", "usageMetadata")
    usage_dict = _as_dict(usage)
    if usage_dict:
        return usage_dict

    payload = {}
    if hasattr(response, "model_dump"):
        payload = response.model_dump()
    elif hasattr(response, "to_dict"):
        payload = response.to_dict()
    elif hasattr(response, "to_json"):
        payload = json.loads(response.to_json())
    elif isinstance(response, dict):
        payload = response

    if "usage_metadata" in payload:
        return _as_dict(payload["usage_metadata"])
    if "usageMetadata" in payload:
        return _as_dict(payload["usageMetadata"])
    return {}


def response_has_text(response: Any) -> bool:
    candidates = _get_value(response, "candidates", "candidates")
    if not candidates:
        return False
    for candidate in candidates:
        content = _get_value(candidate, "content", "content")
        if not content:
            continue
        parts = _get_value(content, "parts", "parts") or []
        for part in parts:
            text = _get_value(part, "text", "text")
            if text:
                return True
    return False


def compute_costs(usage: dict[str, Any], has_text_output: bool) -> CostBreakdown:
    input_tokens = int(usage.get("prompt_token_count", usage.get("promptTokenCount", 0)) or 0)
    output_tokens = int(usage.get("candidates_token_count", usage.get("candidatesTokenCount", 0)) or 0)

    # If text appears unexpectedly, conservatively treat output as text for pricing.
    output_text_tokens = output_tokens if has_text_output else 0
    output_image_tokens = 0 if has_text_output else output_tokens

    input_cost = (input_tokens / 1_000_000) * INPUT_PRICE_PER_M
    output_text_cost = (output_text_tokens / 1_000_000) * OUTPUT_TEXT_PRICE_PER_M
    output_image_cost = (output_image_tokens / 1_000_000) * OUTPUT_IMAGE_PRICE_PER_M

    return CostBreakdown(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        output_text_tokens=output_text_tokens,
        output_image_tokens=output_image_tokens,
        input_cost_usd=input_cost,
        output_text_cost_usd=output_text_cost,
        output_image_cost_usd=output_image_cost,
    )


def save_image_parts(response: Any, output_path_stem: Path) -> list[dict[str, str]]:
    saved_files: list[dict[str, str]] = []
    decoded_parts: list[tuple[bytes, str]] = []
    candidates = _get_value(response, "candidates", "candidates") or []
    for candidate in candidates:
        content = _get_value(candidate, "content", "content")
        parts = _get_value(content, "parts", "parts") if content else None
        if not parts:
            continue
        for part in parts:
            inline_data = _get_value(part, "inline_data", "inlineData")
            if inline_data is None:
                continue
            data = _get_value(inline_data, "data", "data")
            if data is None:
                continue
            mime = _get_value(inline_data, "mime_type", "mimeType") or "image/png"
            if isinstance(data, str):
                # Batch JSONL responses may be base64 strings.
                import base64

                data_bytes = base64.b64decode(data)
            else:
                data_bytes = data
            decoded_parts.append((data_bytes, str(mime)))

    multi_part = len(decoded_parts) > 1
    for part_index, (data_bytes, mime) in enumerate(decoded_parts):
        ext = ".png" if "png" in mime else ".jpg"
        suffix = f"-part{part_index}" if multi_part else ""
        file_path = output_path_stem.parent / f"{output_path_stem.name}{suffix}{ext}"
        file_path.write_bytes(data_bytes)
        saved_files.append({"path": str(file_path), "mime_type": mime})

    return saved_files
