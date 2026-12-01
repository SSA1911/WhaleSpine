# Replaying the archived benchmarks

Run these Git Bash harnesses in a disposable checkout with no other `rustingstrata` process running. Some scripts overwrite the tracked results and stop **all** Windows processes with that name. Relative paths are resolved from the checkout root; quote paths containing spaces.

Set `MODEL` (or `STRATA_MODEL`) to the base GGUF. Set `DRAFT` to the DFlash2 head or `MTP_MODEL` to the MTP head for harnesses that use them. `STRATA_BIN` overrides the patched Windows release executable. For the stock control, set `STRATA_STOCK_BIN` to **v1.3.1** for `run_s9_conditions.sh`, or **v1.3.4** for `replay_run.sh` and `chunk_sweep.sh`. For example:

```bash
MODEL='models/base.gguf' DRAFT='models/draft.gguf' bash bench/repro_acceptance.sh
```

`PROMPT_FILE` selects the external prompt for S7, S7b, the two S8 identity runs, or the S9 escape test. Those original prompt files are not included. For the historical model filenames and binary hashes, see the archived logs and [`artifacts/`](../artifacts/).

`<user>`, `<model-root>`, `<repo>` and `<upstream-repo>` in the evidence replace local path components. Recorded measurements and token counts are from the original runs; prompts containing redactions are not byte-identical replays. The calibration tarball has anonymized owner metadata; its profile and JSON payloads are unchanged.
