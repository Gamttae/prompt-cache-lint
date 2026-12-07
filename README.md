# prompt-cache-lint

**Catch the changes that silently turn prompt-cache hits into misses — before you pay 4-10x more.**

You enabled prompt caching, so why is the bill unchanged? Usually because something near the top
of the prompt changes on every request: a timestamp in the system prompt, tools re-serialized in a
different order, a `cache_control` flag that is missing or in the wrong place. The provider sees a
different prefix and quietly re-bills the whole thing at full price. This tool reads the request
payloads you already send, finds those cache killers, and shows the hit rate and cost you should
expect.

```console
$ prompt-cache-lint analyze examples/anthropic-trace-miss.jsonl
input  examples/anthropic-trace-miss.jsonl  (3 turn(s), anthropic.messages, claude-sonnet-4-20250514)

Prompt-cache lint
  TURN  CODE    SEVERITY  FINDING
  ----  ------  --------  ---------------------------------------------------------------------
  1     PCL001  ERROR     system prompt contains an ISO 8601 timestamp '2026-12-07T09:00:00Z'
  1     PCL005  WARNING   no cache_control breakpoint: Anthropic will not cache this prefix (~1606 tokens)
  2     PCL002  ERROR     tool order changed between turn 1 and turn 2 (search_orders, get_customer, ...
  2     PCL003  ERROR     system prompt text changed between turn 1 and turn 2
  ...

Cache simulation (estimated tokens)
  TURN  TOKENS  PREFIX  CACHED  HIT%   COST($)   SAVED($)
  ----  ------  ------  ------  ----  --------  --------
     1   1,622   1,606       0  0.0%  0.004866  0.000000
     2   1,634   1,622       0  0.0%  0.004902  0.000000
     3   1,645   1,634       0  0.0%  0.004935  0.000000
  total  3 turn(s) | 4,901 tokens | 0.0% cached | $0.014703 vs $0.014703 (saved 0.0%)  [caching never engages]
  pricing  anthropic/claude-sonnet-4 (family match): input $3/M, cached $0.3/M, write $3.75/M
```

Remove the timestamp, keep the tools in one order, add a single `cache_control` breakpoint — the
same trace becomes this:

```console
$ prompt-cache-lint analyze examples/anthropic-trace-cached.jsonl
Prompt-cache lint
  no findings: the prefix looks cache-friendly
  findings: 0 error(s), 0 warning(s), 0 info

Cache simulation (estimated tokens)
  TURN  TOKENS  PREFIX  CACHED   HIT%   COST($)   SAVED($)
  ----  ------  ------  ------  -----  --------  --------
     1   1,610   1,594       0   0.0%  0.006025  -0.001195
     2   1,622   1,610   1,610  99.3%  0.000519   0.004347
     3   1,633   1,622   1,622  99.3%  0.000520   0.004379
  total  3 turn(s) | 4,865 tokens | 66.4% cached | $0.007064 vs $0.014595 (saved 51.6%)
```

Python 3.9+. Standard library only. No API key, no network, no tokenizer download.

## Install

```bash
pip install git+https://github.com/Gamttae/prompt-cache-lint.git
```

Or run it straight from a checkout: `python -m prompt_cache_lint trace.jsonl`.

## The problem

Prompt caching is prefix caching. OpenAI, Anthropic and Gemini all tokenize your request and reuse
the KV cache for the **longest identical prefix**. One changed character early in the prompt and
everything after it is a fresh, full-price token — even if the rest of the prompt is byte-identical.

The usual causes are boring and invisible in code review:

| What changed | Why it hurts |
| --- | --- |
| `system = f"Today is {now}. You are..."` | The first ~20 tokens change every request; the cached prefix is ~20 tokens long |
| `tools=list(tool_registry.values())` | Dict/set iteration order can change between processes or deploys |
| A tool description edited in place | The tool schema sits in the cached prefix |
| `cache_control` added to the last message only | The static system prompt before it is not cached |
| `cache_control` count > 4 | Anthropic rejects the request (max 4 breakpoints) |
| Stable instructions appended after the user's question | Cacheable text is behind the variable text |
| A multi-turn app that "trims" old messages | The prefix itself changes, so nothing matches |

## Quick start

```bash
# Lint + simulate in one report
prompt-cache-lint analyze trace.jsonl

# CI gate: fail on any error and on a hit rate below 60%
prompt-cache-lint analyze trace.jsonl --fail-on-error --min-hit-rate 0.6

# Cost-only simulation, as Markdown for a PR comment
prompt-cache-lint simulate trace.jsonl --format markdown

# Normalize tool order and JSON key order, write canonical requests
prompt-cache-lint fix trace.jsonl --fix-out canonical.jsonl
```

Exit codes: `0` clean, `2` a gate failed (or bad arguments), `3` the input could not be read.

## What it checks

| Code | Severity | Catches |
| --- | --- | --- |
| `PCL001` | error | ISO timestamps, UUIDs, request/session ids, "current date/time" phrases, Unix epochs in the system prompt, first message, tool descriptions, or request metadata |
| `PCL002` | error | Tool definitions added, removed, reordered, or edited between turns |
| `PCL003` | error | System prompt text changes between turns (whitespace-only is a warning: it still changes tokens) |
| `PCL004` | warning | The same tool/system content serialized with a different JSON key order between turns |
| `PCL005` | warning/error | Anthropic `cache_control`: none present, more than 4 breakpoints, or a prefix below the token minimum |
| `PCL006` | info | OpenAI prefix below the 1024-token automatic-cache minimum |
| `PCL007` | warning | Stable text placed after a dynamic value (inside one block or in a later message) |
| `PCL008` | warning | Shared prefix between turns collapses (LCP drop) in a multi-turn trace |

Rules run over a **trace**: the sequence of full request payloads your app sent. Each turn is
compared with the previous one. Single-turn traces can still be linted for PCL001/005/006/007, but
nothing can be inferred about drift.

## Input formats

Detected automatically from the payload:

- **OpenAI Chat Completions** — `messages`, `tools[].function`, system/developer roles
- **OpenAI Responses** — `instructions`, `input` (string or item list)
- **Anthropic Messages** — `system` (string or text blocks), `tools[].input_schema`, `cache_control`
- **Gemini** — `systemInstruction`, `contents`, `tools[].functionDeclarations`

Files can be:

- a single request: `request.json`
- a JSON array of requests, or `{"requests": [...]}` / `{"turns": [...]}`
- JSONL: one request per line (`trace.jsonl`)
- gzip: `trace.jsonl.gz`
- `-` to read JSON or JSONL from stdin

## Simulation model

For each turn the tool computes:

- **tokens** — a cheap estimate: about 4 Latin characters or 1 CJK character per token
- **prefix** — system prompt + tools + every message except the last one
- **cached** — the prefix shared with the previous turn (capped by the current prefix)
- **written** — prefix tokens new to the cache this turn
- **cost** — `cached × cached_price + written × write_price + tail × input_price`

Caching is modeled as **enabled** only when the provider would actually cache: Anthropic needs at
least one `cache_control` breakpoint, OpenAI needs a ≥1024-token prefix, and Gemini is treated like
OpenAI. A cache write on Anthropic costs 1.25× input, so a trace that misses every turn can show a
*saving below zero* — that is the point: a misconfigured cache is more expensive than no cache.

The model assumes the cache is still warm between consecutive turns. Real TTLs (Anthropic 5 minutes
by default, OpenAI minutes) may evict it if your trace spans a long gap; the tool does not know
wall-clock time. It also assumes one request per turn in order.

## Pricing

The built-in table is a small set of approximate public list prices (USD per 1M tokens). Override
it whenever your contract differs:

```bash
prompt-cache-lint analyze trace.jsonl --price-input 3 --price-cached 0.3 --price-write 3.75
prompt-cache-lint analyze trace.jsonl --pricing my-prices.json
```

```json
{"input": 3.0, "cached": 0.3, "write": 3.75, "output": 15.0}
```

Models are matched by the longest known name inside the model string, so dated snapshots such as
`claude-sonnet-4-20250514` resolve to `claude-sonnet-4`. Unknown models fall back to the provider's
cheapest current entry; `--model` forces a specific match. Every price in the table is documented as
approximate for exactly this reason.

## CI gate

```yaml
- run: pip install git+https://github.com/Gamttae/prompt-cache-lint.git
- run: prompt-cache-lint analyze ci/traces.jsonl --fail-on-error --min-hit-rate 0.6
```

`--min-hit-rate` gates the **aggregate** hit rate (`cached tokens / total tokens`). A single-request
trace is always 0%, so gate multi-turn traces. `--fail-on-error` fails on any error-severity
finding. JSON output is written to stdout and gate messages to stderr, so `--format json` stays
machine-readable.

## `fix` and `--fix-out`

`fix` normalizes what can be normalized without changing meaning:

- sorts tool definitions by name
- canonicalizes JSON key order inside tool schemas (and Gemini function declarations)
- writes the normalized requests to `--fix-out` (JSONL in, JSONL out; a single JSON in, JSON out)

It does **not** rewrite your prompts. Findings that need a human decision — moving a timestamp out
of the system prompt, freezing a system prompt, adding `cache_control` — are printed as
recommendations. That is deliberate: silently deleting a timestamp could break the application.

## Caveats and limits

- **The token estimate is not a tokenizer.** It is ~4 characters per Latin token and 1 per CJK
  character. Threshold decisions (1024 / 2048) can be off by 10-20%; pass `--min-cache-tokens` if
  you know the provider's exact minimum for your model (for example, some Claude Haiku models
  require 2048).
- **Traces must contain the full request.** If every line is only the newest user message, the
  computed prefix is small and the hit rate reads near zero. Export what your client actually sent.
- **Prices and cache rules change.** The table is approximate and intentionally overridable. Cache
  TTLs, minimum lengths, write premiums and maximum breakpoints differ by provider and model, and
  providers revise them; check their docs before relying on a number.
- **Everything is a heuristic.** PCL001-PCL008 are pattern rules, not a proof. A fixed example date
  ("order 2026-12-02 shipped late") is ignored, but a timestamp that is stable across the whole
  trace would be flagged on a single-turn trace. A dynamic value that changes per user but not
  between turns is not flagged. Read the finding, not just the count.
- **No API calls.** It never contacts a provider; it only reads files.
- **One request per turn.** Parallel requests, retries, and cache TTL expiry are not modeled.

## Development

```bash
python -m pytest          # 186 tests
python -m ruff check .
```

MIT licensed.
