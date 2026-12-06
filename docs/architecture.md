# Architecture and backend integration

The [scheduler](../src/tamav/graph.py) runs a bounded workflow:

1. [Temporal planning](../src/tamav/planning.py) partitions timestamped source words into emission units and tracks budgeting for planning context separately.
2. [Candidate checks](../src/tamav/contracts.py) associate semantic review with one candidate and check the returned speech against duration, script agreement, voiced coverage, and rate constraints.
3. [Repair selection](../src/tamav/search.py) ranks measured alternatives and uses [case memory](../src/tamav/memory.py) as advisory evidence.
4. [Visual authorization](../src/tamav/visibility.py) identifies permitted render intervals. The optional [compositor](../src/tamav/compositing.py) applies edits within a supplied mask.

## Connect a backend

Implement [`Backend`](../src/tamav/backends.py) for grounding, translation, review, synthesis, and visible-speaker observations. Keep timestamped word IDs stable and use one source clock. A synthesis observation must describe the actual waveform and include both the waveform SHA-256 and the candidate digest. Voiced intervals are relative to the source unit slot. Visual evidence uses global source times and the associated `Unit.source_digest`.

The scheduler returns selected audio references, authorized render windows, and a trace. The backend is responsible for measuring evidence, decoding media, generating masks, and rendering the result. Run the [synthetic example](../examples/replay_transcript.py) to inspect a trace without supplying media.
