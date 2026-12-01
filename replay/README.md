# Run a local replay

Use `report.py` to [verify the archived timings](../README.md) without a model. Use `run.py` to send new requests to a local, OpenAI-compatible chat server that **you** start and control. Python 3 with its standard library is sufficient.

## First run: check one answer

Start RustingStrata with your GGUF and a loopback address. Choose a context that fits your machine; 2,048 tokens is sufficient for the smoke workload. Get the exact model ID from your server's `/v1/models`, then run from the repository root, substituting the port and model ID:

```sh
python replay/run.py --endpoint http://127.0.0.1:8207 --model YOUR_MODEL_ID --workload smoke --out smoke-01
```

Use a **new** output directory each time. The endpoint is the server origin, without `/v1`. The client sends one short code excerpt to establish context, then asks which configuration key a function reads. Only the second turn is graded. A fast but wrong, empty or truncated answer is not a pass. No process is started or stopped, and recorded measurements are not written into `bench/`.

On success the command exits zero. Open `smoke-01/turns.jsonl`: the seed should have `answer_pass: null`, and the scored turn should have `finish: "stop"`, `answer_pass: true` and `error: null`. The grader ignores surrounding whitespace and letter case, but not formatting or extra explanation. A missing cache count means *unknown*, not zero. `run.json` records the workload and prompt hashes, model ID and requested sampling settings. Neither file stores the answer or prompt text. On error the command exits nonzero and preserves the attempted turns.

**Tested locally:** RustingStrata 1.3.0 with Qwen3.8-27B-GSQ-RCO-IQ2_S on CUDA (RTX 4070 SUPER) completed the smoke workload and returned the expected key. This was a functional check, not a speed comparison. Use a local HTTP server without authentication for this client; it does not send a bearer token.

## Deep replay

Replace `smoke` with `deep` and choose another output directory. This sends the redacted archive's large repository context and two follow-ups to the local server. It can take a long time and requires a server configured for the full input **plus** output budget (historical context setting: 131,072). Do not use `deep` as a connectivity check. The free-form questions have no exact answer key: a complete response is not proof of correctness. Redactions can change tokenization, so do not compare new wall times directly with historical rows.

## Comparing runs

Keep the model, workload and sampling fixed unless one is the variable under test. Start each arm with an equivalent cache state, then keep its server running across the turns. Count the one-token prefix seed separately. Report cache hits only when the server reports them. A smoke run checks the client and the model's answer; it is not a performance comparison.

Before sharing results, record the engine build, model hash, backend, hardware and driver, context, KV format, chunk size and calibration state. Remove local paths from any command or logs you attach. The client cannot infer these settings from an API model ID.

Uses RustingStrata by Vasyl Trefilov.
