---
name: holo-plane-jepa-dev
description: >-
  Use this skill whenever designing, implementing, refactoring, configuring, or
  testing code in the Holo-Plane-JEPA (TPV-JEPA) Physical AI repository (`holo_plane_jepa`).
  Enforces the repository's spec-driven development gate, SOLID one-class-per-file
  architecture, layer boundaries, shape-annotated `forward` methods, registries,
  verification loop, and per-topic blog post workflow defined in AGENTS.md.
---

# Holo-Plane-JEPA (TPV-JEPA) Coding Skill

Follow this workflow alongside the always-on rules in [AGENTS.md](../../../AGENTS.md) for every non-trivial coding task in this repository.

## 1. Spec Gate (Before Writing Code)

1. Check that the request answers all five **Spec-Driven Development** questions in `AGENTS.md`:
   - **What is it?**
   - **Who is it for?**
   - **What is it not?** (hard boundaries)
   - **What does done look like?** (observable tests/checks)
   - **What features must it have?**
2. If any answer is missing or ambiguous, stop and ask for the missing items in a single message before writing code.
3. Write the short spec (in your reply or under `docs/` for larger work) and confirm before implementing.
4. Translate "What does done look like?" into explicit verification criteria (tests/checks first).

## 2. Repository Layout & Layer Boundaries

Place files in the standard `holo_plane_jepa` layout:

```text
src/holo_plane_jepa/
├── nn/          # Low-level layers, tri-plane (HW, DH, WD) ops, attention
├── models/      # Context/target encoders, predictors, world-model assemblies
├── datasets/    # Multi-camera driving video datasets and transforms
├── training/    # Losses, EMA/target schedules, trainers, evaluators
└── registries/  # MMDetection-style component registries and config builder
configs/         # YAML configs supporting base-file inheritance & overrides
tests/           # Unit and integration tests (mirroring src/holo_plane_jepa/)
docs/            # Architecture docs (with Mermaid) and docs/blog/ topic posts
```

Enforce strict dependency direction:
- `nn` must never import `models`, `training`, or `datasets`.
- `datasets` must never import `models` or `training`.
- `models` may import `nn` and `registries`, never `training`.

## 3. Implementation Checklist

Before finishing any module edit, verify:

- [ ] **One class per file** (`PEP 8` module and class names).
- [ ] **SOLID & simple**: minimum code needed; no speculative abstractions or unrequested flexibility.
- [ ] **Registries**: swappable components (encoders, view lifters, predictors, losses, heads) are registered via the registry rather than `if/elif` chains.
- [ ] **Config-driven**: hyperparameters and component choices live in YAML configs with base-file inheritance (`configs/`).
- [ ] **Shape-annotated `forward`**: every tensor operation line in `forward` has an inline tensor shape comment (e.g., `# (B, C, H, W)` for `HW`, `# (B, C, D, H)` for `DH`, `# (B, C, W, D)` for `WD`).
- [ ] **Docstrings & why-comments**: public classes/functions have docstrings; comments explain *why*, not *what*.
- [ ] **Logging & errors**: use `loguru` (`from loguru import logger`) and explicit exception handling; no silent failures.
- [ ] **Licenses**: any new third-party dependency uses an MIT or Apache-2.0 license.

## 4. Verification Loop

1. Write unit and/or integration tests under `tests/` covering both expected shapes/outputs and invalid inputs/failure paths.
2. Run the test suite:
   ```bash
   pytest tests/
   ```
3. Loop until all tests pass cleanly without skipped or relaxed assertions. Do not push to `main` unless explicitly requested.

## 5. Documentation & Blog Post Gate

- Update relevant documentation and Mermaid diagrams under `docs/` when architecture or interfaces change.
- For every new topic (feature, model change, study, or experiment), create a beginner-friendly post under `docs/blog/` (or the project page) following the `AGENTS.md` **Blog Post per Topic** rules:
  - Open with **Why** and **What** (with headline measured numbers).
  - Build concepts from scratch with a worked example or visual, expanding every acronym on first use.
  - Include figures/animations with explicit "what to notice" captions.
  - Report honest baseline comparisons, failures, and open questions with no hype words.
