# WhaleSpine

WhaleSpine is the research archive for a DFlash2 correctness fix in [RustingStrata](https://github.com/RustingStudio/RustingStrata). The fix [merged upstream in #113](https://github.com/RustingStudio/RustingStrata/pull/113) and first shipped in [v1.4.0](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.4.0). Use upstream for the engine; you don’t need to build this fork.

**On our RTX 4070 SUPER 12 GB, no-draft finished both deep-chat replay turns sooner.** We tested Qwen3.8-Flash-Next GSQ-RCO Q2_0 with greedy decoding, a warm prefix cache and more than 100k tokens of context. DFlash2 generated tokens faster, but it took longer to process new input and produced longer replies. All eight replies finished normally. These are historical runs, not benchmarks of a current upstream release.

| Time to complete a reply (two passes per arm) | No draft | Corrected DFlash2 |
|---|---:|---:|
| Replay turn 2 | 86.9 / 79.2 s | 103.7 / 98.5 s |
| Replay turn 6 | 86.4 / 87.6 s | 101.4 / 100.2 s |

To reproduce this table from the archived requests, run the following from the repo root. It needs Python 3 only: no GPU, weights, or server. Missing, duplicate, or failed requests produce an error rather than a partial comparison.

```sh
python replay/report.py bench/dflash_warm_cells.jsonl
```

For a new measurement against your own server, see [Run a local replay](replay/README.md).

[Per-request records](bench/dflash_warm_cells.jsonl) · [Test setup, synthetic benchmarks, Windows build notes and reproduction steps](docs/findings.md)

### What the fix changed

On hyper-connection models, RustingStrata fed the draft head one hidden-state stream instead of the average it was trained on. On the same 8k synthetic prompt, stock v1.3.4 accepted 72 of 168 draft tokens; the patched build accepted 96 of 96. That establishes the capture fix. A repetitive prompt is not a reliable predictor of chat latency.

A separate [upstream issue #114](https://github.com/RustingStudio/RustingStrata/issues/114) tracks the memory cost of reserving full-context KV caches for sliding-window drafter layers. If upstream ships window-aware caching, the warm replay above is the comparison to repeat. No serving speedup from that change has been measured here.

The [harnesses and logs](bench/) and [binary hashes, compiler version and head provenance](artifacts/) accompany the findings. RustingStrata is by Vasyl Trefilov; this fork retains its [license](LICENSE.md).
