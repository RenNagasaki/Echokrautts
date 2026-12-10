"""Per-language model resolution and checkpoint download (SPEC §14.3).

A wrapper process serves exactly one language, chosen at startup
(``config.language``). The model for each language is defined in
``config.languages``:

- ``en`` → the official multilingual base ``F5TTS_v1_Base`` (auto-downloaded by
  F5-TTS itself; no explicit checkpoint/vocab).
- ``de``/``fr``/``ja`` → community finetunes (CC-BY-NC) whose checkpoint + vocab
  are fetched from HuggingFace into ``models/`` and passed to F5-TTS as local
  files.

The same :func:`resolve_model` is used by the bootstrap (to pre-download every
language at install time) and by the engine (to load the active language at
startup) — so there is one source of truth for repo/file mapping. HuggingFace
and F5-TTS imports are lazy so this module imports without those heavy deps.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import hfcache, i18n, ndjson, progress, torch_compat
from .config import Config, load_config


@dataclass
class ResolvedModel:
    arch: str  # F5-TTS architecture name (F5TTS_v1_Base | F5TTS_Base)
    ckpt_file: str = ""  # local path to checkpoint, "" → let F5-TTS auto-download
    vocab_file: str = ""  # local path to vocab.txt, "" → architecture default


def language_entry(config: Config, language: Optional[str] = None) -> dict:
    lang = language or config.language
    entry = config.languages.get(lang)
    if entry is None:
        raise ValueError(
            f"unknown language {lang!r}; configured: {sorted(config.languages)}"
        )
    return entry


# F5 checkpoint extensions in priority order. XTTS uses ``model.pth`` (a different
# extension) + a ``config.json``, so a custom XTTS model directory never matches
# here — the two backends can share the same custom-model folder safely.
_F5_CKPT_EXTS = (".safetensors", ".pt", ".ckpt")


def resolve_custom_model(config: Config) -> Optional[ResolvedModel]:
    """A user-supplied F5 finetune dropped into ``models/echokraut_custom/``.

    Returns a :class:`ResolvedModel` with local checkpoint/vocab paths when the
    folder holds a usable F5 checkpoint, else ``None``. The checkpoint is the
    first match of ``*.safetensors`` → ``*.pt`` → ``*.ckpt`` (sorted). ``vocab.txt``
    is used if present; ``arch.txt`` (single line) overrides the architecture
    (default ``F5TTS_Base``, the arch most community finetunes use).
    """
    d = config.custom_model_path
    if not d.is_dir():
        return None
    ckpt: Optional[str] = None
    for ext in _F5_CKPT_EXTS:
        matches = sorted(d.glob(f"*{ext}"))
        if matches:
            ckpt = str(matches[0])
            break
    if ckpt is None:
        return None
    vocab = d / "vocab.txt"
    arch_file = d / "arch.txt"
    arch = arch_file.read_text(encoding="utf-8").strip() if arch_file.is_file() else ""
    # log_once: same resolver runs per worker (pool of n) — see ndjson.log_once.
    ndjson.log_once(i18n.t("model.custom", engine="F5", name=Path(ckpt).name))
    return ResolvedModel(
        arch=arch or "F5TTS_Base",
        ckpt_file=ckpt,
        vocab_file=str(vocab) if vocab.is_file() else "",
    )


def resolve_model(config: Config, language: Optional[str] = None) -> ResolvedModel:
    """Resolve a language to a concrete (arch, checkpoint, vocab).

    A user-supplied custom finetune (``models/echokraut_custom/``) overrides the
    configured model, but only for the ACTIVE language — pre-download of the other
    languages keeps using their HuggingFace mapping.

    For finetunes this downloads (or reuses the cache for) the checkpoint and
    vocab via ``hf_hub_download`` and returns local file paths. For the base
    model it returns empty paths so F5-TTS handles the download itself.
    """
    if (language or config.language) == config.language:
        custom = resolve_custom_model(config)
        if custom is not None:
            return custom

    entry = language_entry(config, language)
    arch = entry.get("arch", "F5TTS_v1_Base")
    repo = entry.get("hf_repo")
    if not repo:
        return ResolvedModel(arch=arch)
    repo = hfcache.safe_relative(repo)

    from huggingface_hub import hf_hub_download  # lazy

    # The hub cannot create symlinks on a normal Windows account and says so at
    # length before falling back to copying, which works. See hfcache.
    hfcache.silence_symlink_warning()
    cache_dir = str(config.models_path)
    ckpt = hf_hub_download(repo_id=repo, filename=entry["ckpt_file"], cache_dir=cache_dir)
    vocab = ""
    if entry.get("vocab_file"):
        vocab = hf_hub_download(
            repo_id=repo, filename=entry["vocab_file"], cache_dir=cache_dir
        )
    return ResolvedModel(arch=arch, ckpt_file=ckpt, vocab_file=vocab)


F5_BASE_REPO = "SWivid/F5-TTS"
"""Base checkpoints, fetched by f5-tts itself into ``hf_cache_dir`` (= models/):
``cached_path("hf://SWivid/F5-TTS/...")`` in ``F5TTS.__init__`` (f5-tts 1.2.0)."""
F5_VOCODER_REPO = "charactr/vocos-mel-24khz"
"""Vocos vocoder, ``hf_hub_download(cache_dir=hf_cache_dir)`` in
``utils_infer.load_vocoder``; every F5 load fetches it, finetunes included."""


def model_paths(config: Config, engine_id: str = "f5") -> list[Path]:
    """Every path under ``models/`` that F5's weights occupy: the hub-cache folders
    of each configured language's ``hf_repo``, the base model and the vocoder.
    ``ValueError`` for a repo id that could leave ``models/``."""
    repos = [entry["hf_repo"] for entry in config.languages.values() if entry.get("hf_repo")]
    paths: list[Path] = []
    for repo in dict.fromkeys([*repos, F5_BASE_REPO, F5_VOCODER_REPO]):
        paths.extend(hfcache.repo_cache_paths(config.models_path, repo))
    return paths


def download_all(config: Config, languages: Optional[list[str]] = None) -> None:
    """Pre-download the checkpoints for every configured language (install time).

    ``languages`` narrows it to those codes. The native bootstrap passes only
    the ACTIVE language (lazy install, plan ``qwen3-und-lazy-install.md`` §3.3);
    a language switch is a restart that downloads the next one. The container
    does the same (``src.container download``); without a flag every language.

    Idempotent: HuggingFace caching means re-runs are fast. Each language is
    reported as an NDJSON ``log`` line (start/done) plus per-file ``progress``
    events with a live percentage, via the tqdm hook in :mod:`src.progress`.
    """
    config.models_path.mkdir(parents=True, exist_ok=True)
    mp = progress.ModelProgress()
    # One patch around the whole loop: huggingface_hub binds its tqdm reference
    # on first import, so re-patching per language would leave later languages
    # reporting under the first one's label. Instead the subclass reads the
    # current label from ``mp`` (set per language via ``stage``).
    with mp.patch():
        for lang, entry in config.languages.items():
            if languages is not None and lang not in languages:
                continue
            mp.stage(f"{lang}: ")
            ndjson.log(i18n.t("model.loading", name=f"F5 ({lang})"))
            if entry.get("hf_repo"):
                resolve_model(config, lang)
            else:
                # Base model: instantiate F5-TTS to trigger its own weight download.
                from f5_tts.api import F5TTS  # lazy

                F5TTS(model=entry.get("arch", "F5TTS_v1_Base"), hf_cache_dir=str(config.models_path))
            ndjson.log(i18n.t("model.ready", name=f"F5 ({lang})"))


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point (run inside the venv). Without a flag it downloads every
    configured language; `--active-language` only the language the server is
    about to load (native bootstrap and container, lazy install)."""
    import sys
    import traceback

    args = sys.argv[1:] if argv is None else argv
    try:
        cfg = load_config()
        torch_compat.prepare()
        only = [cfg.language] if "--active-language" in args else None
        download_all(cfg, only)
    except Exception as exc:  # noqa: BLE001 — surface as a fatal NDJSON error
        traceback.print_exc(file=sys.stderr)
        ndjson.error(i18n.t("model.download_failed", name="F5", error=exc), fatal=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
