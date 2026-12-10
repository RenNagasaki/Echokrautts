"""``docker/images.json`` against the engine registry, and the tag lists of ``docker/matrix.py``.

The workflows publish exactly what these two files say, so a missing engine or a wrong
tag would only show up on GHCR after a release.
"""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from src import engines

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY = "ghcr.io/rennagasaki/echokrautts"


def _load_matrix_module():
    spec = importlib.util.spec_from_file_location("docker_matrix", REPO_ROOT / "docker" / "matrix.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


matrix = _load_matrix_module()
DATA = matrix.load()
IMAGES = DATA["images"]


def _image(engine: str, variant: str) -> dict:
    return matrix.find(IMAGES, engine, variant)


def test_registry_is_the_public_ghcr_image():
    assert DATA["registry"] == REGISTRY


def test_exactly_the_twelve_images_of_the_matrix():
    pairs = sorted((image["engine"], image["variant"]) for image in IMAGES)
    gpu = ["f5", "omnivoice", "qwen-0.6b", "qwen-1.7b", "xtts"]
    expected = sorted([(e, v) for e in gpu for v in ("cuda", "rocm")] + [("moss", "cpu"), ("pocket", "cpu")])
    assert pairs == expected


def test_every_engine_has_an_image_and_no_image_has_an_unknown_engine():
    assert {image["engine"] for image in IMAGES} == set(engines.ENGINES)


def test_gpu_only_engines_have_no_cpu_image():
    gpu_only = {spec.id for spec in engines.ENGINES.values() if spec.gpu_backends}
    assert gpu_only == {"qwen-0.6b", "qwen-1.7b", "omnivoice"}
    assert [image for image in IMAGES if image["engine"] in gpu_only and image["variant"] == "cpu"] == []


def test_build_gpu_backend_is_forced_never_auto():
    assert {image["gpu_backend"] for image in IMAGES} == {"cuda", "rocm", "cpu"}
    for image in IMAGES:
        assert image["gpu_backend"] == image["variant"]


def test_runtime_gpu_backend_and_torch_per_variant():
    expected = {
        "cuda": ("auto", "2.7.0", "https://download.pytorch.org/whl/cu128"),
        "rocm": ("rocm", "2.8.0", "https://download.pytorch.org/whl/rocm6.4"),
        "cpu": ("cpu", "2.7.0", "https://download.pytorch.org/whl/cpu"),
    }
    for image in IMAGES:
        got = (image["runtime_gpu_backend"], image["torch"], image["torch_index"])
        assert got == expected[image["variant"]], image


def test_no_duplicate_engine_variant_pair():
    counts = Counter((image["engine"], image["variant"]) for image in IMAGES)
    assert [pair for pair, n in counts.items() if n > 1] == []


def test_each_alias_exactly_once_on_its_image():
    owners = Counter(alias for image in IMAGES for alias in image["aliases"])
    assert owners == {"latest": 1, "latest-rocm": 1, "latest-cpu": 1}
    assert _image("omnivoice", "cuda")["aliases"] == ["latest"]
    assert _image("omnivoice", "rocm")["aliases"] == ["latest-rocm"]
    assert _image("pocket", "cpu")["aliases"] == ["latest-cpu"]


def test_load_rejects_an_alias_outside_the_latest_family(tmp_path):
    data = json.loads(json.dumps(DATA))
    data["images"][0]["aliases"] = ["stable"]
    path = tmp_path / "images.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="'stable'"):
        matrix.load(path)


def test_load_rejects_another_schema_version(tmp_path):
    path = tmp_path / "images.json"
    path.write_text(json.dumps({"version": 2, "registry": REGISTRY, "images": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema version 2"):
        matrix.load(path)


def test_release_tags_of_an_alias_image():
    assert matrix.tags(_image("omnivoice", "cuda"), REGISTRY, "0.0.4.0", prerelease=False) == [
        f"{REGISTRY}:0.0.4.0-omnivoice-cuda",
        f"{REGISTRY}:latest-omnivoice-cuda",
        f"{REGISTRY}:0.0.4.0",
        f"{REGISTRY}:latest",
    ]


def test_release_tags_of_a_suffixed_alias():
    assert matrix.tags(_image("pocket", "cpu"), REGISTRY, "0.0.4.0", prerelease=False) == [
        f"{REGISTRY}:0.0.4.0-pocket-cpu",
        f"{REGISTRY}:latest-pocket-cpu",
        f"{REGISTRY}:0.0.4.0-cpu",
        f"{REGISTRY}:latest-cpu",
    ]


def test_prerelease_gets_only_the_versioned_engine_tag():
    assert matrix.tags(_image("omnivoice", "cuda"), REGISTRY, "0.0.4.0", prerelease=True) == [
        f"{REGISTRY}:0.0.4.0-omnivoice-cuda",
    ]


def test_release_tags_without_alias():
    assert matrix.tags(_image("xtts", "rocm"), REGISTRY, "0.0.4.0", prerelease=False) == [
        f"{REGISTRY}:0.0.4.0-xtts-rocm",
        f"{REGISTRY}:latest-xtts-rocm",
    ]


def test_manual_tags_never_touch_latest():
    assert matrix.manual_tags(_image("omnivoice", "cuda"), REGISTRY, "main", "abc123") == [
        f"{REGISTRY}:main-omnivoice-cuda",
        f"{REGISTRY}:sha-abc123-omnivoice-cuda",
    ]


def test_matrix_all_lists_every_image_without_aliases():
    include = matrix.matrix(IMAGES)["include"]
    assert len(include) == 12
    assert include[0] == {
        "engine": "omnivoice", "variant": "cuda", "gpu_backend": "cuda", "runtime_gpu_backend": "auto",
        "torch_index": "https://download.pytorch.org/whl/cu128", "torch": "2.7.0",
    }


def test_matrix_filters_by_engine_and_variant():
    assert [(i["engine"], i["variant"]) for i in matrix.matrix(IMAGES, engine="qwen-0.6b")["include"]] == [
        ("qwen-0.6b", "cuda"), ("qwen-0.6b", "rocm"),
    ]
    assert [i["engine"] for i in matrix.matrix(IMAGES, variant="cpu")["include"]] == ["pocket", "moss"]


def test_matrix_filter_without_image_raises():
    with pytest.raises(ValueError, match="no image for engine=moss variant=cuda.*moss-cpu"):
        matrix.matrix(IMAGES, engine="moss", variant="cuda")


def test_cli_tags_uses_the_given_registry(capsys):
    code = matrix.main(["tags", "--engine", "xtts", "--variant", "cuda", "--version", "1.2", "--registry", "r/x"])
    assert code == 0
    assert capsys.readouterr().out.splitlines() == ["r/x:1.2-xtts-cuda", "r/x:latest-xtts-cuda"]


def test_cli_manual_tags_default_registry(capsys):
    code = matrix.main(["manual-tags", "--engine", "moss", "--variant", "cpu", "--tag", "main", "--sha", "f00"])
    assert code == 0
    assert capsys.readouterr().out.splitlines() == [f"{REGISTRY}:main-moss-cpu", f"{REGISTRY}:sha-f00-moss-cpu"]


def test_cli_matrix_prints_github_json(capsys):
    assert matrix.main(["matrix", "--engine", "pocket", "--variant", "all"]) == 0
    assert json.loads(capsys.readouterr().out) == {"include": [{
        "engine": "pocket", "variant": "cpu", "gpu_backend": "cpu", "runtime_gpu_backend": "cpu",
        "torch_index": "https://download.pytorch.org/whl/cpu", "torch": "2.7.0",
    }]}


def test_cli_invalid_filter_exits_1_with_message(capsys):
    assert matrix.main(["matrix", "--engine", "moss", "--variant", "rocm"]) == 1
    assert "no image for engine=moss variant=rocm" in capsys.readouterr().err
