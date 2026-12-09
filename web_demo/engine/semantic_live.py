"""Live semantic report generation (Gemini/Gemma VLM API or manual report validation)."""

from __future__ import annotations

import base64
import io
import os
import re
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps

SEMANTIC_PROMPT = """
You are the semantic-evidence branch. Inspect only visible pixels;
ignore filename, metadata, and source claims.

Inspect each category in turn: anatomy; object structure; text and symbols; geometry
and spatial relationships; lighting, shadows, and reflections; texture; boundaries;
and possible local editing. Report both clearly visible inconsistencies and
localized irregularities worth reviewing when grounded in visible structure. They do not need
to prove AI generation. Never output a class, label, boolean, score, confidence,
probability, severity, or verdict.

Do not invent or feel required to find a defect. Blur, shallow depth of field,
compression, occlusion, unreadable small text, overlapping hair, and missing fine
detail are not suspicious by themselves. If they fully explain an apparent issue,
put it only under OBSERVATION LIMITATIONS. Treat marks as malformed text only when
they are clearly linguistic and sharp enough to inspect; diagrams, handwriting,
patterns, faint marks, and overexposed content are not text anomalies.

Report all independently grounded observations that could help a human reviewer.
Do not stop after finding the first issue and do not impose a fixed observation count.
For each candidate, write two to four sentences covering its category, precise region,
concrete visible structure, why it merits review, and
"Possible ordinary explanation: ..." Use cautious, specific wording. Do not repeat
the same visual issue in different categories. If no grounded candidate remains,
use the no-observation sentence below.

Return plain English text exactly in this format:

SCENE SUMMARY
<Describe the main subjects, setting, actions, and visible layout in two to four sentences.>

SUSPICIOUS OBSERVATIONS
- <[category] region — observation. Possible ordinary explanation: ...>
or
- No specific suspicious detail is supported at the visible level of detail.

OBSERVATION LIMITATIONS
- <Relevant limitation.>
or
- No significant viewing limitation.

Do not return JSON, tables, code fences, or an authenticity conclusion.
"""

DEFAULT_VLM_MODEL = "gemma-4-26b-a4b-it"
MAX_SIDE = 2048

PUBLIC_URL="https://fails-frontier-rom-delayed.trycloudflare.com"

def prepare_clean_png(path: Path, max_side: int = MAX_SIDE) -> bytes:
    """Decode RGB image without metadata as PNG bytes (matches build_sematic_reports.ipynb)."""
    original = path.read_bytes()
    if path.suffix.lower() == ".dng":
        import rawpy

        with rawpy.imread(io.BytesIO(original)) as raw:
            image = Image.fromarray(raw.postprocess(use_camera_wb=True, output_bps=8))
    else:
        with Image.open(io.BytesIO(original)) as src:
            rgba = ImageOps.exif_transpose(src).convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    clean = Image.new("RGB", image.size)
    clean.paste(image)
    buf = io.BytesIO()
    clean.save(buf, format="PNG")
    data = buf.getvalue()
    if len(data) > 13_500_000:
        # Shrink slightly if PNG exceeds Google AI Studio inline payload limit
        clean.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        clean.save(buf, format="PNG")
        data = buf.getvalue()
    return data


def _extract_report_text(body: dict[str, Any]) -> tuple[str, str | None]:
    candidates = body.get("candidates") or []
    candidate = candidates[0] if candidates else {}
    finish = candidate.get("finishReason")
    if finish and finish not in ("STOP", "MAX_TOKENS"):
        raise ValueError(f"VLM stopped with finishReason={finish}")
    parts = candidate.get("content", {}).get("parts", [])
    value = "".join(p.get("text", "") for p in parts if not p.get("thought", False)).strip()
    if not value or len(value) > 20_000:
        raise ValueError("Empty or oversized VLM semantic report.")
    headings = ("SCENE SUMMARY", "SUSPICIOUS OBSERVATIONS", "OBSERVATION LIMITATIONS")
    for heading in headings:
        value = re.sub(rf"(?m)^{heading}\s*:\s*$", heading, value)
    return value, body.get("modelVersion")


def generate_semantic_report(
    image_path: Path,
    api_key: str | None = None,
    model_id: str = DEFAULT_VLM_MODEL,
) -> dict[str, Any]:
    key = (api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "No Gemini/Google AI Studio API key provided. Enter an API key in the UI, set GEMINI_API_KEY, paste a manual report, or choose Skip Semantic."
        )
    png_bytes = prepare_clean_png(image_path)
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": SEMANTIC_PROMPT},
                    {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(png_bytes).decode("ascii")}},
                ],
            }
        ],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 4096},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    # url = PUBLIC_URL
    resp = requests.post(
        url,
        json=payload,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        timeout=90,
    )
    if resp.status_code != 200:
        detail = resp.text[:600]
        raise RuntimeError(f"Google AI Studio API error (HTTP {resp.status_code}): {detail}")
    report, model_version = _extract_report_text(resp.json())
    return {
        "report": report,
        "model_id": model_version or model_id,
        "source": "live_vlm",
    }
