# TAMAV

**TAMAV** is a multi-agent research framework for temporally aligned audiovisual translation. It coordinates source planning, translation, speech synthesis, quality checks, and selective visual editing through pluggable backends.

## Framework Components

| Mechanism | Code | What it enforces |
| --- | --- | --- |
| Emission-first planning | `src/tamav/planning.py` | A dynamic program conserves timestamped source words. Visual cuts are weak cues at admissible boundaries, not permission to cut speech. Emission and contextual planning have separate 6 s and 12 s caps. |
| Context isolation and audio admission | `src/tamav/contracts.py` | Only grounded constraints reach the translation adapter. A semantic verdict belongs to one source/candidate pair. Realized duration, selected-script agreement, voiced coverage, and the cumulative 1.20 rate cap remain distinct checks. |
| Critic-guided repair | `src/tamav/graph.py`, `src/tamav/search.py` | Bounded proposals and retry levels, typed expert feedback, measured ranking, and voice/naturalness non-regression on repair commits. Candidate parent/depth and failed attempts remain in the trace. |
| Selective visual execution | `src/tamav/visibility.py`, `src/tamav/compositing.py` | Only voiced, trusted, non-conflicting visible-speaker windows can drive a region. A binary source mask bounds edits; the source picture is preserved when visual evidence is insufficient. |
| Quality memory and replay | `src/tamav/memory.py`, `src/tamav/training.py` | Source-disjoint measured cases provide advisory routing. Optional GRPO includes group-relative advantages and the masked clipped loss with reference KL; it does not ship a trained policy. |

## Quick start

```sh
python -m pip install -e .
tamav-replay
python examples/replay_transcript.py
python -m unittest discover -s tests -v
```

The replay uses synthetic observations and prints a JSON execution trace. The default runtime requires Python 3.10+ and no model downloads. Install `.[vision]` for the NumPy/OpenCV compositor and `.[training]` for the optional PyTorch loss.

## Repository layout

| Directory | Purpose |
| --- | --- |
| [`src/tamav/`](src/tamav) | Framework, orchestration, backend protocol, and data contracts |
| [`examples/`](examples) | Runnable synthetic example |
| [`docs/`](docs) | Architecture and integration guide |
| [`tests/`](tests) | Workflow and optional-dependency tests |
| [`.github/workflows/`](.github/workflows) | Automated checks |

## Attach your backbones

Implement the `tamav.Backend` protocol and call `tamav.run(timeline, shots, target_language, backend, source_family=...)`. Timestamped words must have stable IDs and use one source clock. The graph returns selected audio references and authorized render windows. See the [architecture guide](docs/architecture.md) for integration details.

The backend must measure the **actual returned waveform** and supply its SHA-256 plus the reviewed candidate digest. `voiced` intervals are local to the current source slot. Visual evidence uses global source times and the same `Unit.source_digest`. The API checks evidence consistency but cannot authenticate measurements submitted by a backend. ASR agreement verifies realization of the selected script, not translation fidelity; speaker similarity and naturalness are engineering proxies, not human judgments.

This is a compact, adapter-based release of the research mechanisms, not a drop-in copy of the full experimental system. No model weights, private paths, source clips, experiment recipes, or benchmark results are distributed here.

For development and bug reports, see [CONTRIBUTING.md](CONTRIBUTING.md).
