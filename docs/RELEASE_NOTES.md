# Release notes

Text for the GitHub release of the next tag. When the release is created, move the
`Unreleased` entries under a heading with the tag and paste them into the release body.

## Unreleased

- **XTTS weights now stay in `models/`.** Up to 0.0.3.x, XTTS-v2 (1.8 GB) was downloaded into the
  home HuggingFace cache (`~/.cache/huggingface`, in Docker `/root/.cache/huggingface` outside the
  `/data/models` volume, so containers downloaded it again on every start). Existing installs
  download XTTS once more into `models/` on the first start after the update; the old copy in the
  home HuggingFace cache (`hub/models--tts-hub--XTTS-v2`) is no longer used and can be deleted by
  hand.
