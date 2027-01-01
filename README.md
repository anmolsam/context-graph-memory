# context-graph-memory

A temporal context graph for multi-agent AI systems. Store typed relationships and observations in a local SQLite database, ask what was valid at a given time, and build a cited context pack that fits a token budget.

**Python 3.10+ · Standard library only at runtime · SQLite WAL · MIT**

An agent follows a retry procedure. The procedure changes from one retry to two. A reader can recover either version with its source, traverse from the agent to the procedure, and flag a disagreement if two active sources still give different limits.

## 60-second quickstart

From a checkout, install in an active virtual environment with `python -m pip install -e .`. Run these commands in a directory without an existing `memory.sqlite`. The first observation in a fresh database has ID 1.

```sh
context-graph init
context-graph add-entity agent-a --type agent --recorded-at 2026-01-01
context-graph add-entity procedure-retry --type procedure --recorded-at 2026-01-01
context-graph link agent-a follows procedure-retry --source guide:1 --recorded-at 2026-01-01
context-graph observe procedure-retry limit 1 --source decision-1 --recorded-at 2026-01-01
context-graph observe procedure-retry limit 2 --source decision-2 --recorded-at 2026-01-10 --supersedes 1
context-graph query procedure-retry --history
context-graph pack agent-a --as-of 2026-01-10 --budget 100
context-graph audit --as-of 2026-01-10 --json
```

The pack includes four items and uses 77 of the 100 estimated tokens.

```text
[entity:1] "agent-a" type="agent" [provenance:1 "registry:agent-a"]
[observation:2] "procedure-retry" "limit" = "2" [provenance:5 "decision-2"]
[edge:1] "agent-a" -["follows"]-> "procedure-retry" [provenance:3 "guide:1"]
[entity:2] "procedure-retry" type="procedure" [provenance:2 "registry:procedure-retry"]
```

Repeat the pack command with `--as-of 2026-01-09` to recover the earlier limit. Run `python examples/retry.py retry.sqlite` for a [two-hop example](examples/retry.py) that compares both dates and checks the graph.

## Follow links in one direction

Two workers share a policy. With the default two-hop pack, a walk from `worker-a` can reach `worker-b` through that policy. Use `outgoing` to follow the policy without pulling in the other worker's task. Use `incoming` from the policy to find who follows it.

Run this example in a directory without an existing `shared.sqlite`.

```sh
context-graph --db shared.sqlite add-entity worker-a
context-graph --db shared.sqlite add-entity worker-b
context-graph --db shared.sqlite add-entity policy
context-graph --db shared.sqlite link worker-a follows policy --source plan:1
context-graph --db shared.sqlite link worker-b follows policy --source plan:2
context-graph --db shared.sqlite observe worker-b task unrelated --source queue:2
context-graph --db shared.sqlite observe policy limit 2 --source rule:1
context-graph --db shared.sqlite pack worker-a --direction outgoing
context-graph --db shared.sqlite query policy --direction incoming
```

The pack includes the limit and its source `rule:1`. The query returns both workers with the original arrows pointing toward `policy`.

## Architecture

```mermaid
flowchart LR
    subgraph DB[SQLite WAL]
        E[Entities] --- L[Typed edges]
        O[Observations] --> E
        O --> L
        P[Provenance] --> O
        P --> E
        P --> L
    end
    W[CLI and Python writes] --> DB
    DB --> T[Time filter and BFS]
    T --> Q[Query]
    T --> B[Score and pack]
    DB --> A[Audit state and history]
    Q --> R[CLI and read-only MCP]
    B --> R
    A --> R
    DB --> S[Stats]
    S --> R
```

Each write holds a short `BEGIN IMMEDIATE` transaction across duplicate detection, evidence insertion and any correction. Readers use a consistent snapshot. SQLite waits up to 200 ms for a busy lock, with up to five attempts and exponential backoff at transaction boundaries. Use a separate `GraphStore` per thread. Initialization rejects unrelated or unsupported schemas and leaves them intact.

## Why flat vector RAG struggles with evolving state

Semantic similarity helps locate relevant text. When several agents edit the same state, a flat collection of chunks leaves additional questions unanswered.

| Failure mode | How the graph handles it |
| --- | --- |
| Both versions of a decision are similar, with no validity interval to select between them. | Filter by inclusive start and exclusive end at a chosen instant. |
| An old relationship can silently go stale. | Audit the age of each active edge since its last verification. |
| A retrieved claim can lose its provenance or citation. | Every pack line includes a record ID, a provenance ID and the source. |
| Conflicting values can appear together without warning. | Group active observations by entity and predicate, and test single-valued relations for competing targets. |
| Text similarity cannot reliably follow multiple relationships. | Traverse incoming and outgoing typed edges from one or more stable keys. |
| Duplicate chunks and long passages consume the prompt budget. | Hash repeated writes, visit each record once and admit complete lines under a character cap. |

## CLI reference

Use `context-graph` or `python -m context_graph_memory`. Place `--db PATH` or `--json` before or after the subcommand. The default database is `memory.sqlite`. Run `context-graph COMMAND --help` for all arguments.

| Command | Behavior |
| --- | --- |
| `init` | Create a WAL database or check the existing schema. |
| `add-entity KEY` | Upsert metadata with `--name`, `--type`, `--attributes '{"priority":2}'` and optional `--source`. Omitted metadata is preserved. |
| `link SUBJECT RELATION TARGET --source REF` | Add a directed edge between existing keys. Use `--functional` to declare the relation single-valued. |
| `observe KEY PREDICATE VALUE --source REF` | Add a text observation. For an edge, use `observe --edge ID PREDICATE VALUE --source REF`. |
| `query [KEY]` | Return the seed, reached entities, edges and observations. Use `--hops N` (default 1), `--history`, `--as-of TIME` or `--search TEXT`. Supply a key, search text or both. |
| `pack KEY [KEY ...]` | Build cited context with `--budget N` (512), `--hops N` (2), `--decay F` (0.7), `--as-of TIME` and `--json`. |
| `audit` | Report conflicts, stale edges and orphans. Accepts `--stale-days N` (30), repeatable `--functional RELATION`, `--as-of TIME` and `--json`. |
| `export` | Print complete JSON arrays for entities, edges, observations and provenance, including history. |
| `mcp` | Serve newline-delimited JSON-RPC on stdio using an existing database in read-only mode. |

Writes accept `--agent-id`, `--excerpt` and `--recorded-at`. Both `link` and `observe` also accept `--confidence`, `--valid-from`, `--valid-to` and `--supersedes ID`. Use the numeric ID from the corresponding table, available in the write's JSON response.

Both `query` and `pack` accept `--direction`. At each hop, `outgoing` follows subject to target, `incoming` follows target to subject, and `both` (default) follows either direction. A query needs a key for `incoming` or `outgoing`.

Search is a literal, case-insensitive substring match over metadata, edge endpoints and relations, observation text, sources and excerpts. With a key it filters the neighborhood. Without a key it searches the graph. `--history` includes superseded, expired and future records.

Successful commands exit 0, including an audit with findings. Use `total` in the audit JSON to enforce a clean graph. Input and database errors go to stderr with exit 1. Argument parsing errors exit 2.

## Data model and temporal semantics

| Table | Contents |
| --- | --- |
| `entities` | Stable key, numeric ID, display name, optional type, JSON attributes, creation and latest recording time. |
| `edges` | Directed subject, relation and target keys, functional declaration, confidence, validity, recording time, provenance ID and successor ID. |
| `observations` | Exactly one entity key or edge ID, predicate, text value, confidence, validity, recording time, provenance ID and successor ID. |
| `provenance` | Source URI, document ID or citation in `source`, optional excerpt and agent ID, recording time and optional edge verification reference. |

- **Time.** ISO 8601 dates and timestamps are normalized to UTC. A date starts at midnight. Naive timestamps use UTC. Recording time defaults to now. Validity defaults to `[recorded_at, open)`. A record is active when `valid_from <= as_of < valid_to`, with a missing end extending indefinitely.
- **Corrections.** A replacement preserves the subject and relation or predicate. It closes the previous interval at the new start and sets the old row's `superseded_by` in one transaction. The old version remains visible before that instant. Same-instant corrections retain a zero-duration history entry. A competing second correction of the same parent is rejected.
- **Scope.** `--as-of` selects valid time, including backdated information. Entity metadata is the current registry entry. Store changing claims as observations for historical queries. Current reads hide annotations on inactive edges.
- **Identity.** SHA-256 covers canonical JSON content including the citation, confidence and explicit validity bounds where applicable. Generated times and local provenance IDs are excluded so retries return the existing ID without adding evidence rows. A new entity without a citation gets a local `registry:KEY` reference.
- **Validation.** Keys and required text must be nonempty. Confidence is finite and in `[0, 1]`. New validity intervals must have positive length. Edge endpoints and observation subjects must exist.

## Packing and ranking

Breadth-first traversal preserves each edge's stored direction. Depth ranges from 0 to 4. Seeds have depth 0. Entities use their shortest distance from any seed along the allowed paths. An edge uses one plus the distance to its subject for `outgoing`, its target for `incoming`, or its nearer endpoint for `both`. An observation inherits the depth of its subject. Only reached records count toward included and dropped items.

```text
recency_weight = 1 / (1 + age_in_days / 30)
score          = recency_weight * confidence * decay ** hops
tokens         = ceil(len(text) / 4)
```

Age runs from the validity start to the reference time. Entities use their recording time and confidence 1. Negative ages count as zero. The per-hop multiplier must be in `(0, 1]`.

The packer considers seed entities first. Within each group, it sorts by descending score, then record kind and numeric ID. It skips any line that would exceed the budget and continues with smaller candidates. Fix `--as-of` for repeatable scores. A budget of zero produces an empty string.

The cap covers the exact rendered `text`, including citations, spaces and separating newlines. The character estimate is independent of model tokenizers. Plain output sends the text to stdout without a trailing newline and counts to stderr. JSON includes `text`, scored `items`, `items_included`, `items_dropped`, `estimated_tokens` and `budget`. Only the text is intended for the prompt.

## Audit rules

The read-only report has `counts`, `details` and a `total`. Each conflicting group counts once.

- **Contradictions** group distinct active text values by entity key and predicate.
- **Conflicting edges** group distinct active targets by subject and functional relation. A declaration on a link persists for that relation across versions. An audit flag applies only to that run.
- **Inconsistent supersessions** flag missing successors, mismatched subjects or relations, broken validity boundaries and cycles.
- **Stale edges** are active links whose last verification is strictly older than the threshold. The clock starts at `valid_from`. A later active edge observation with predicate `confirmed` or `verified`, positive confidence and value `true`, `yes` or `1` resets it. A dated `GraphStore.refresh_edge(id, source)` records a separate provenance refresh. Future confirmations are ignored.
- **Orphans** have no incident edge or observation anywhere in history.

## Python API

Open the quickstart database with the same read-only mode the MCP server uses.

```python
from context_graph_memory import GraphStore
from context_graph_memory.audit import audit
from context_graph_memory.pack import build_pack

with GraphStore("memory.sqlite", read_only=True) as graph:
    past = graph.query("procedure-retry", as_of="2026-01-09")
    assert past["observations"][0]["value"] == "1"
    pack = build_pack(graph, ["agent-a"], direction="outgoing", budget=100, as_of="2026-01-10")
    print(pack.text)
    print(audit(graph, as_of="2026-01-10")["counts"])
```

`GraphStore.neighborhood`, `GraphStore.query` and `build_pack` accept `direction="both"` (default), `"outgoing"` or `"incoming"`.

For writes, open `GraphStore(path)`. Methods `add_entity`, `link` and `observe` return typed records. Pass `supersedes=old.id` to correct an edge or observation. Use `graph.observe(None, "confirmed", "yes", "review:1", edge_id=edge.id)` to confirm an edge. The [example](examples/retry.py) shows the complete lifecycle.

## Read-only MCP tools

Start `context-graph --db memory.sqlite mcp`. Each request and response occupies one JSON line. The server supports `initialize`, `ping`, `tools/list` and `tools/call`. SQLite opens with `mode=ro` and `query_only=ON`. Requests cannot change the database path. Stdout carries protocol messages only.

| Tool | Arguments and result |
| --- | --- |
| `graph_query` | Supply `key`, `search` or both. Optional `hops`, `direction` (with a key), `include_history` and `as_of`. Returns matching graph records. |
| `graph_pack` | Supply a nonempty `seeds` array. Optional `budget`, `hops`, `direction`, `decay` and `as_of`. Returns the same pack as the JSON CLI. |
| `graph_audit` | Optional `stale_days`, `functional_relations` array and `as_of`. Returns counts and details. |
| `graph_stats` | Optional `as_of` for active edge counting. Returns `entities`, `edges`, `active_edges`, `superseded_edges`, `observations`, `provenance` and `journal_mode`. |

Edge totals include history. The active count uses the requested instant, while the superseded count tracks rows with a successor. An edge awaiting a future correction can count in both.

This request builds the quickstart pack.

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"graph_pack","arguments":{"seeds":["agent-a"],"budget":100,"as_of":"2026-01-10"}}}
```

Read JSON from `result.content[0].text` when `result.isError` is false. Invalid protocol requests and unknown tools return JSON-RPC errors. Valid calls that fail, such as a missing seed, return a text result with `isError: true`.

## Development

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
context-graph --help
pytest -q
ruff check .
ruff format --check .
mypy --strict src tests
```

With build tools already installed, use `python -m pip install --no-index --no-build-isolation -e .` for an offline editable install. The [CI workflow](.github/workflows/ci.yml) runs on Python 3.10, 3.12 and 3.13.

## License

[MIT](LICENSE)
