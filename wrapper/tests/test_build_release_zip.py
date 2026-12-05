"""The release archive builder.

The layout is not a preference, it is a contract with the C# host: it extracts
this archive into ``<installRoot>/echokrautts`` and runs
``bootstrap/bootstrap.py`` from there. A wrong prefix, a missing module or a
stray ``.venv`` are all silent failures — the archive builds, uploads, and only
breaks on a user's machine. Hence these tests.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT = REPO_ROOT / "build-release-zip.py"

# The whole module asks git what to package, so without git there is nothing to
# assert. This matters in CI: the pipeline runs on `python:3.12-slim`, where the
# checkout is done by the runner's helper container and the job image itself has
# no git binary at all.
pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git on PATH")


def _load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_builder():
    return _load_script(SCRIPT, "build_release_zip_under_test")


@pytest.fixture(scope="module")
def builder():
    if not SCRIPT.is_file():
        pytest.skip("build script not present")
    return _load_builder()


@pytest.fixture(scope="module")
def archive(builder, tmp_path_factory):
    try:
        out = builder.build(tmp_path_factory.mktemp("dist") / "EchokrauTTS.zip")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("needs a git checkout with git on PATH")
    with zipfile.ZipFile(out) as zf:
        yield {"path": out, "names": zf.namelist(), "zip": zf}


def test_contents_sit_at_the_archive_root(archive):
    """No ``wrapper/`` prefix: the host extracts INTO the install directory."""
    assert "bootstrap/bootstrap.py" in archive["names"]
    assert not any(n.startswith("wrapper/") for n in archive["names"])


def test_everything_the_wrapper_needs_to_run_is_present(archive):
    """A missing file here is a broken install, not a failed build."""
    for required in (
        "bootstrap/bootstrap.py",
        "bootstrap/install_win.ps1",
        "bootstrap/install_linux.sh",
        "config.json",
        "pyproject.toml",
        "src/__init__.py",
        "src/server.py",
        "src/engine.py",
        "src/static/index.html",  # the built-in web UI 404s without it
    ):
        assert required in archive["names"], required


def test_runtime_state_and_build_dirt_stay_out(archive):
    """These are gitignored, so asking git is what keeps them out."""
    for name in archive["names"]:
        assert "__pycache__" not in name, name
        assert not name.startswith(".venv"), name
        assert not name.startswith(".state"), name
        assert not name.startswith("models/"), name
        assert not name.endswith(".zip"), name  # never package the archive itself


def test_samples_folder_is_shipped_empty(archive):
    """The voice pack lands here at first start; the folder must exist."""
    assert "samples/.gitkeep" in archive["names"]
    assert not [n for n in archive["names"] if n.startswith("samples/") and n != "samples/.gitkeep"]


def test_uncommitted_files_are_packaged_too(builder, tmp_path, monkeypatch):
    """The trap this replaced: `git ls-files` alone drops brand-new modules.

    A release built right after writing a file would then be missing exactly
    the code the release was for.
    """
    wrapper = tmp_path / "wrapper"
    (wrapper / "src").mkdir(parents=True)
    (wrapper / "src" / "brand_new.py").write_text("x = 1", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)

    assert "src/brand_new.py" in builder.collect_files(wrapper)


def test_gitignored_files_are_not_packaged(builder, tmp_path):
    """The flip side: 'would git track it' is the whole inclusion rule."""
    wrapper = tmp_path / "wrapper"
    (wrapper / "src").mkdir(parents=True)
    (wrapper / "src" / "keep.py").write_text("x = 1", encoding="utf-8")
    (wrapper / "src" / "secret.log").write_text("noise", encoding="utf-8")
    (wrapper / ".gitignore").write_text("*.log\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)

    files = builder.collect_files(wrapper)
    assert "src/keep.py" in files
    assert "src/secret.log" not in files


@pytest.mark.parametrize("venv", [".venv-qwen", ".venv-omnivoice", ".venv"])
def test_an_untracked_group_venv_never_lands_in_the_zip(builder, tmp_path, venv):
    """Uses the real wrapper/.gitignore: until 2026-12-03 it named only `.venv/`
    and `.venv-test/`, so a release built next to a Qwen install shipped its venv."""
    wrapper = tmp_path / "wrapper"
    (wrapper / "src").mkdir(parents=True)
    (wrapper / "src" / "keep.py").write_text("x = 1", encoding="utf-8")
    site = wrapper / venv / "Lib" / "site-packages"
    site.mkdir(parents=True)
    (site / "torch.py").write_text("x = 1", encoding="utf-8")
    (wrapper / venv / "pyvenv.cfg").write_text("home = x", encoding="utf-8")
    shutil.copyfile(REPO_ROOT / "wrapper" / ".gitignore", wrapper / ".gitignore")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)

    files = builder.collect_files(wrapper)
    assert "src/keep.py" in files
    assert [f for f in files if f.startswith(venv + "/")] == []


@pytest.mark.parametrize("build", ["build", "build_test_kit"])
def test_build_is_reproducible(builder, tmp_path, build):
    """Two builds of the same sources must be byte-identical (release and test kit).

    Otherwise 'has the package actually changed?' cannot be answered by
    comparing two files, which is the only cheap check a human release does.
    """
    try:
        first = getattr(builder, build)(tmp_path / "one.zip").read_bytes()
        second = getattr(builder, build)(tmp_path / "two.zip").read_bytes()
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("needs a git checkout with git on PATH")
    assert first == second


def test_no_partial_file_survives_a_build(archive):
    """An interrupted build must not leave something that looks finished."""
    assert not list(archive["path"].parent.glob("*.part"))


def test_archive_entries_are_readable(archive):
    """A zip whose entries cannot be read is a zip nobody can install."""
    assert archive["zip"].testzip() is None
    assert archive["zip"].read("config.json").strip().startswith(b"{")


def test_developer_notes_stay_out(archive):
    """The per-directory CLAUDE.md files are for development, not for users."""
    assert not any(n.rsplit("/", 1)[-1] == "CLAUDE.md" for n in archive["names"])
    assert "src/engine.py" in archive["names"]


def test_release_archive_carries_no_test_kit_files(archive):
    """The tester kit is a separate archive; release users get no test runner."""
    assert "AMD-Test.bat" not in archive["names"]
    assert not any(n.startswith("tools/") for n in archive["names"])


@pytest.fixture(scope="module")
def kit(builder, tmp_path_factory):
    try:
        out = builder.build_test_kit(tmp_path_factory.mktemp("kit") / "EchokrauTTS-AMD-Test.zip")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("needs a git checkout with git on PATH")
    with zipfile.ZipFile(out) as zf:
        yield {"names": zf.namelist(), "zip": zf}


def test_kit_puts_wrapper_and_tools_side_by_side(kit):
    """windows-test.ps1 finds the wrapper as <root>/wrapper next to <root>/tools."""
    names = kit["names"]
    assert "wrapper/bootstrap/bootstrap.py" in names
    assert "wrapper/bootstrap/install_win.ps1" in names
    assert "wrapper/src/torch_compat.py" in names
    assert "tools/windows-test.ps1" in names
    assert "tools/windows-test-all.ps1" in names
    assert "tools/windows-test-env.py" in names
    assert "AMD-Test.bat" in names
    assert not [n for n in names if not n.startswith(("wrapper/", "tools/")) and n != "AMD-Test.bat"]


def test_kit_batch_file_has_crlf_and_runs_the_runner_for_rocm_win(kit):
    """A double-clicked batch file with LF endings can fail as 'window flashed, nothing happened'."""
    bat = kit["zip"].read("AMD-Test.bat")
    assert b"\n" not in bat.replace(b"\r\n", b"")
    assert b'"%~dp0tools\\windows-test-all.ps1" -ExpectBackend rocm_win -Pack' in bat


def test_kit_powershell_runners_are_ascii(kit):
    """Windows PowerShell 5.1 reads a BOM-less script as ANSI, so non-ASCII text would be mangled."""
    kit["zip"].read("tools/windows-test-all.ps1").decode("ascii")


def test_kit_leaves_developer_notes_and_build_dirt_out(kit):
    for name in kit["names"]:
        assert name.rsplit("/", 1)[-1] != "CLAUDE.md", name
        assert "__pycache__" not in name, name
        assert not name.endswith(".zip"), name


def _load_env_probe():
    return _load_script(REPO_ROOT / "tools" / "windows-test-env.py", "windows_test_env_under_test")


def test_env_probe_lists_installed_packages_with_versions():
    """packages-<venv>.txt is how a tester's torch/transformers versions reach the evaluation."""
    import importlib.metadata

    report = _load_env_probe().report()
    assert f"pytest=={importlib.metadata.version('pytest')}" in report.splitlines()


def test_env_probe_reports_a_torch_import_failure_instead_of_raising(monkeypatch):
    """A venv whose torch does not import is the case the report exists for."""
    monkeypatch.setitem(sys.modules, "torch", None)
    lines = _load_env_probe().torch_report()
    assert lines == ["torch: import failed: ModuleNotFoundError: import of torch halted; None in sys.modules"]
