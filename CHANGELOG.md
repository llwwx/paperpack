# Changelog

## Unreleased

- Show clipboard status on a separate line so long output paths cannot split the copy confirmation.
- Added `--strict-budget` to measure complete Markdown and XML bundles, retry with a smaller content allowance and exit 1 before writing or copying when no candidate fits.
- Counted the final report itself and exposed remaining tokens, truncation and omission totals in previews. Existing `--max-tokens` commands retain their advisory target.
- Included a three-epoch example and bilingual guidance on interpreting offline counts and failed budget checks.
