"""Generate the fixed concept vocabulary from selected training exemplars.

Expected layout: ``selected_root/<class_name>/*.(png|jpg|...)``. Representative
and boundary samples should be selected from the training split only.
"""

from __future__ import annotations

import argparse
import base64
import getpass
import json
import mimetypes
import os
import re
from pathlib import Path


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def openai_client():
    """Read an API key safely; never store or print it."""
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        key = getpass.getpass("OPENAI_API_KEY (hidden input): ").strip()
    if not key:
        raise RuntimeError("No API key provided. Create one at https://platform.openai.com/api-keys")
    return OpenAI(api_key=key)


def data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def clean(text: str, max_length: int) -> list[str]:
    concepts = []
    for line in text.splitlines():
        item = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip().lower()
        if item and len(item) <= max_length and item not in concepts:
            concepts.append(item)
    return concepts


def main() -> None:
    parser = argparse.ArgumentParser(description="GPT-5 concept vocabulary generation")
    parser.add_argument("--selected_root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="gpt-5")
    parser.add_argument("--max_images", type=int, default=8)
    parser.add_argument("--max_concept_length", type=int, default=35)
    args = parser.parse_args()
    client = openai_client()
    by_class = {}
    for class_dir in sorted(path for path in args.selected_root.iterdir() if path.is_dir()):
        images = sorted(path for path in class_dir.iterdir()
                        if path.suffix.lower() in IMAGE_SUFFIXES)[:args.max_images]
        if not images:
            continue
        prompt = (
            f"The images are training-only representative and boundary examples for class "
            f"'{class_dir.name}' in medical dataset '{args.dataset}'. Identify stable, visible, "
            "class-relevant medical imaging cues grounded in these images. Each cue must be "
            f"concise (at most {args.max_concept_length} characters), visually checkable, and "
            "not generic textbook knowledge. Return only one cue per line, without explanation."
        )
        content = [{"type": "input_text", "text": prompt}]
        content.extend({"type": "input_image", "image_url": data_url(path)} for path in images)
        response = client.responses.create(
            model=args.model,
            input=[{"role": "user", "content": content}],
        )
        by_class[class_dir.name] = clean(response.output_text, args.max_concept_length)
        print(f"{class_dir.name}: {len(by_class[class_dir.name])} concepts")

    concepts, concepts_to_class = [], []
    for class_index, values in enumerate(by_class.values()):
        concepts.extend(values); concepts_to_class.extend([class_index] * len(values))
    payload = {"dataset": args.dataset, "model": args.model,
               "class_names": list(by_class), "concepts_by_class": by_class,
               "concepts": concepts, "concepts_to_class": concepts_to_class}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
