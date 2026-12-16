## Change

<!-- What behavior changed, and why? -->

## Test-first evidence

- [ ] A failing test reproduced the missing behavior or defect before implementation.
- [ ] `uv run ruff format` completed.
- [ ] `uv run ruff check` passed.
- [ ] `uv run ty check` passed.
- [ ] `uv run pytest` passed without lowering coverage.
- [ ] Optimized output was compared with the unoptimized NumPy oracle.

## Compiler correctness

- [ ] Shared and graph-visible intermediates remain materialized.
- [ ] Reused buffers have non-overlapping lifetimes.
- [ ] Serialization and optimization idempotence are covered where applicable.

## CUDA and performance

- [ ] CUDA tests ran on named hardware, or the hardware-gated limitation is stated.
- [ ] No benchmark number is included without raw samples and environment metadata.
- [ ] Documentation distinguishes modeled memory from measured memory.

## Notes

<!-- Link result JSON/profiles, or state exactly what remains unverified. -->
