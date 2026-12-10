"""Image matrix and tag lists for the Docker workflows, read from ``docker/images.json``.

CLI (used by ``.github/workflows/docker-*.yml``)::

    python3 docker/matrix.py matrix [--engine ID|all] [--variant cuda|rocm|cpu|all]
    python3 docker/matrix.py tags --engine ID --variant V --version X [--prerelease] [--registry R]
    python3 docker/matrix.py manual-tags --engine ID --variant V --tag T --sha S [--registry R]

``matrix`` prints the GitHub matrix JSON, the tag commands print one full image reference per line.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

IMAGES_FILE = Path(__file__).resolve().parent / "images.json"
SCHEMA_VERSION = 1
ALL = "all"
ALIAS_PREFIX = "latest"


def load(path: Path = IMAGES_FILE) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported schema version {data.get('version')!r}, expected {SCHEMA_VERSION}")
    for image in data["images"]:
        for alias in image.get("aliases", []):
            if alias != ALIAS_PREFIX and not alias.startswith(ALIAS_PREFIX + "-"):
                raise ValueError(f"{path}: alias {alias!r} of {_name(image)} must be 'latest' or 'latest-<suffix>'")
    return data


def _name(image: dict) -> str:
    return f"{image['engine']}-{image['variant']}"


def matrix(images: list[dict], engine: str = ALL, variant: str = ALL) -> dict:
    selected = [
        image for image in images
        if engine in (ALL, image["engine"]) and variant in (ALL, image["variant"])
    ]
    if not selected:
        raise _no_image(images, engine, variant)
    return {"include": [{key: value for key, value in image.items() if key != "aliases"} for image in selected]}


def find(images: list[dict], engine: str, variant: str) -> dict:
    for image in images:
        if image["engine"] == engine and image["variant"] == variant:
            return image
    raise _no_image(images, engine, variant)


def _no_image(images: list[dict], engine: str, variant: str) -> ValueError:
    published = ", ".join(_name(image) for image in images)
    return ValueError(f"no image for engine={engine} variant={variant}; published images: {published}")


def tags(image: dict, registry: str, version: str, prerelease: bool) -> list[str]:
    name = _name(image)
    result = [f"{registry}:{version}-{name}"]
    if prerelease:
        return result
    result.append(f"{registry}:latest-{name}")
    for alias in image.get("aliases", []):
        suffix = alias[len(ALIAS_PREFIX):]
        result.append(f"{registry}:{version}{suffix}")
        result.append(f"{registry}:{alias}")
    return result


def manual_tags(image: dict, registry: str, tag: str, sha: str) -> list[str]:
    name = _name(image)
    return [f"{registry}:{tag}-{name}", f"{registry}:sha-{sha}-{name}"]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--file", type=Path, default=IMAGES_FILE)
    commands = parser.add_subparsers(dest="command", required=True)

    m = commands.add_parser("matrix")
    m.add_argument("--engine", default=ALL)
    m.add_argument("--variant", default=ALL)

    for command in ("tags", "manual-tags"):
        c = commands.add_parser(command)
        c.add_argument("--engine", required=True)
        c.add_argument("--variant", required=True)
        c.add_argument("--registry", help="defaults to the registry in images.json")
        if command == "tags":
            c.add_argument("--version", required=True)
            c.add_argument("--prerelease", action="store_true")
        else:
            c.add_argument("--tag", required=True)
            c.add_argument("--sha", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        data = load(args.file)
        images = data["images"]
        if args.command == "matrix":
            print(json.dumps(matrix(images, args.engine, args.variant), separators=(",", ":")))
            return 0
        image = find(images, args.engine, args.variant)
        registry = args.registry or data["registry"]
        if args.command == "tags":
            lines = tags(image, registry, args.version, args.prerelease)
        else:
            lines = manual_tags(image, registry, args.tag, args.sha)
    except ValueError as exc:
        print(f"matrix.py: {exc}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
