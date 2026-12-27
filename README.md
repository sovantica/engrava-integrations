# Engrava Integrations

[![CI](https://github.com/sovantica/engrava-integrations/actions/workflows/ci.yml/badge.svg)](https://github.com/sovantica/engrava-integrations/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/engrava-integrations.svg)](https://pypi.org/project/engrava-integrations/)
[![Python](https://img.shields.io/pypi/pyversions/engrava-integrations.svg)](https://pypi.org/project/engrava-integrations/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Agent memory you can open and read, for LangGraph, Google ADK and the OpenAI Agents SDK.**

For Python developers who already have an agent and want to see what it remembers. Keep your framework and its
memory interface, and change the backend. What the adapter stores becomes records in one SQLite file, which you
can inspect and query with [Engrava](https://github.com/sovantica/engrava), the memory database for AI agents.

![Terminal recording: demo.py saves two notes about Maria through the LangGraph store and prints them back, then engrava query lists both notes as a table from agent-memory.db.](https://raw.githubusercontent.com/sovantica/engrava-integrations/v0.1.1/docs/assets/engrava-integrations-demo.gif)

- **No server and no account.** One file, opened inside your Python process.
- **Your framework's own interface.** The adapter goes where the built-in memory goes. The differences are listed for
  each adapter below.
- **Open to look at.** List and search the stored records from the command line or from Python.
- **Only what you need.** One extra per framework. MIT licence.

| Framework | Use | In place of | Guide |
|---|---|---|---|
| LangGraph | `EngravaStore` | `InMemoryStore`, `PostgresStore` | [LangGraph](https://docs.engrava.ai/getting-started/langgraph/) |
| Google ADK | `EngravaMemoryService` | `InMemoryMemoryService`, `SqliteMemoryService` | [Google ADK](https://docs.engrava.ai/getting-started/google-adk/) |
| OpenAI Agents SDK | `EngravaSessionStore`, then `store.session(id)` | `SQLiteSession` | [OpenAI Agents SDK](https://docs.engrava.ai/getting-started/openai-agents-sdk/) |

## Quick start

No API key and no model needed. This one uses the LangGraph store; the guides above have an example for each framework.

```bash
pip install "engrava-integrations[langgraph]"
```

Save this as `engrava.yaml`:

```yaml
database:
  path: ./agent-memory.db
# Search by words only. Remove these lines when you set up an embedding provider.
search:
  default_vector_weight: 0
```

Save this as `demo.py` in the same folder, and run it:

```python
from engrava_integrations.langgraph import EngravaStore

with EngravaStore.open("engrava.yaml") as store:
    maria = ("maria", "preferences")
    store.put(maria, "reports", {"text": "Maria prefers short bullet lists in weekly reports."})
    store.put(maria, "release-day", {"text": "Releases ship on Tuesdays."})

    print(store.get(maria, "release-day").value["text"])
    print(store.search(maria, query="bullet lists")[0].value["text"])
```

```text
Releases ship on Tuesdays.
Maria prefers short bullet lists in weekly reports.
```

Now look at what your agent has stored:

```bash
engrava --db agent-memory.db query "SELECT source, essence FROM thought ORDER BY essence"
```

```text
source           essence
---------------  ---------------------------------------------------------------
langgraph-store  {"text": "Maria prefers short bullet lists in weekly reports."}
langgraph-store  {"text": "Releases ship on Tuesdays."}
```

In your graph, pass the store where you pass one today: `builder.compile(store=store)`.

## Good to know

- **The built-in store may be enough.** The frameworks' own SQLite stores keep data on disk too. Use Engrava when you
  want to inspect and query what is stored.
- **One writer per file.** Open one store per database file and share it inside your process.
- **Search matches words** until you set up an [embedding provider](https://docs.engrava.ai/guides/embeddings/). A
  LangGraph search also returns items that do not match, after the ranked ones, with score `None`. The OpenAI Agents
  SDK adapter replays the conversation and has no search of its own.
- **Google ADK memories keep text only,** and ADK saves a session to memory when you call `add_session_to_memory`.
- **Three frameworks today.** Support order for further frameworks is undecided; it will follow checks of each
  framework's interface and maintenance status.

## The configuration file

All three adapters open a store from the path of an Engrava config file,
written `engrava.yaml` in the examples below, and there is no default
location. The smallest working file is two lines:

```yaml
database:
  path: ./agent-sessions.db
```

Use a database file dedicated to the adapter's records, separate from any file
your agent also writes memories into. The full set of config keys is documented
in the [Engrava README](https://github.com/sovantica/engrava).

## OpenAI Agents SDK session adapter

An Engrava-backed `agents.memory.Session` for the
[OpenAI Agents SDK](https://github.com/openai/openai-agents-python): pass it
to `Runner.run(..., session=...)` wherever you would pass the SDK's own
`SQLiteSession`, and get the same conversation-history behaviour (with two
documented exceptions, cancellation and a clear the store refuses; see
below), stored as ordinary,
inspectable records in an Engrava store you name.

```bash
pip install "engrava-integrations[openai-agents]"
```

```python
from agents import Agent, Runner
from engrava_integrations.openai_agents import EngravaSessionStore

with EngravaSessionStore.open("engrava.yaml") as store:
    session = store.session("thread-123")
    agent = Agent(name="assistant", instructions="Be helpful.")
    result = Runner.run_sync(agent, "hello", session=session)
```

**Lifecycle is synchronous only.** `EngravaSessionStore.open` / `.close()`
and plain `with` are the whole public lifecycle surface. There is no
`aopen`, no `aclose`, and no `async with`. Both block for as long as opening
or closing takes, and both refuse outright, raising `LifecycleOnEventLoopError`
without doing anything else, when called from a thread that currently has a
running event loop, since blocking that thread would freeze its own loop (and
closing could deadlock outright if an admitted call still needs that loop to
make progress). A store owns exactly one Engrava database, opened once; call
`store.session(...)` as many times as you like, for the same id or
different ones, to get cheap views onto it. There is no default store
location: name a config (`engrava.yaml`) that points at a database dedicated
to session history, separate from any store an agent also writes memories
into. Pointing session history at the same file as a model-facing memory
store blurs two different trust domains into one file.

### How an async program uses a synchronous lifecycle

1. **Own the store across the event loop's lifetime (recommended):**

   ```python
   with EngravaSessionStore.open("engrava.yaml") as store:
       asyncio.run(main(store))
   ```

   Nothing about the lifecycle can be cancelled this way, and `close` runs
   only after the loop it was used from has already finished.

2. **From inside a running loop, offload through a worker thread:**

   ```python
   store = await asyncio.to_thread(EngravaSessionStore.open, "engrava.yaml")
   ...
   await asyncio.to_thread(store.close)
   ```

   This pattern is for programs that do not cancel these particular
   awaits. Cancelling them has real costs: cancelling the await of
   `to_thread(open)` does **not** stop the opening already running in its
   worker thread. If it goes on to succeed, you now have an open store
   (database connection, background thread and loop) that nobody holds a
   reference to, and nothing closes it before the process exits.
   Cancelling the await of `to_thread(close)` **while it is still queued**
   (the worker pool has not picked it up yet) means it never runs at all,
   so the store stays open; cancelling it once it is already running does
   not stop it either: it keeps running to completion, and your caller just
   stops waiting for the result.

### Failure handling

1. **Ordinary failures: any exception other than the two below.** That
   includes an error from the store, a collaborator, a logging handler, the
   operating system (a thread that cannot be started) or the event loop's
   own machinery. These get the full guarantees. You receive the error. The
   adapter leaves nobody waiting and never keeps accepting calls on a
   background loop that is gone. `open` is all-or-nothing: if opening the
   store, the open-time ordering read or a disclosure below fails, the store
   is closed again, the adapter's background thread is shut down and joined,
   and the original error is raised. `close` drains every call already
   admitted, running or still queued, then closes the store and tears the
   background loop down. It runs on a dedicated closer thread, or on your own
   thread if that one cannot be started, and every `close()` call waits until
   it has finished, cleanup included. If the store's own close never ran at
   all (the background loop refused to run it), every `close()` waiting on it
   raises an error saying the store is still open, and calling `close()` again
   tries again.
2. **Cancellation of an `await`.** Cancelling an awaited `Session` call
   cancels that call inside the store (see "Cancellation is Engrava's" below).
   Cancelling an `await asyncio.to_thread(...)` around `open` or `close` has
   the two consequences described in the second pattern above.
3. **Interrupts: `KeyboardInterrupt` and `SystemExit` (`Ctrl-C`,
   `sys.exit()`).** These can arrive between any two lines of code, even in
   the middle of cleanup, so **this adapter makes no promise to recover from
   them**. An interrupt that reaches your thread while `open` or `close` is
   waiting, or while a call is being handed to the background loop, is
   re-raised to you at once, as itself (if you press `Ctrl-C` again while the
   first is still being handled, that second one may be the one you see). The
   adapter then tries to finish what was already started (closing and
   shutting down what an interrupted `open` produced, finishing an interrupted
   close), but that is best effort, and anything it does not reclaim stays
   until the process exits.

**If the adapter's own background loop dies.** `asyncio` lets
`KeyboardInterrupt` and `SystemExit` escape an event loop by design, so a
misbehaving collaborator (an embedding provider, a hook, a producer) that
raises either one directly on the adapter's background loop ends that loop
outright, with work still pending on it. The adapter records that exception
instead of re-raising it on its background thread, and translates it: it
stops accepting calls, fails every call still in flight with a typed
`SessionStoreDiedError` chained to whatever ended the loop, and releases
anyone waiting on a close. A later call, and a later `close()`, are refused
the same way; `close()` on a store whose loop has already died returns at
once without touching the underlying connection, since it belonged to a
loop that no longer exists. Like everything under an interrupt, this is
best effort.

**The cost of a close that raises.** If the underlying Engrava store's own
`close()` raises (say its own bounded wait expired while its physical close
kept running in the background), that error reaches you immediately,
and the adapter's background thread and event loop are **left running, on
purpose, for the rest of the process**. The adapter never stops them itself
in this case, so whatever the store's own close chose to leave running is
never cut short. The same holds when `open` fails and closing the
just-opened store raises or ends in cancellation: you get the original
error, with the close's outcome attached to it as a note, and that attempt's
thread and loop stay. The cost:
one thread and one loop remain per such failure, holding
whatever the pending close holds; process exit can still interrupt the
background close; opening the same database file again before it finishes can meet a
SQLite lock the old attempt is still holding; and a second close of the same
store returns `None` and certifies nothing about whether the physical close
ever finished.

**The background-work rule, for anyone writing a collaborator (embedding
provider, hook, producer).** Tasks still on the adapter's loop when a normal
close finishes are cancelled rather than awaited. Any cleanup that actually matters must be awaited *inside*
the call that started it, before that call returns to the adapter. Such cleanup must never be
left running as a detached, fire-and-forget task and relied upon to finish
later.

### Logged at open

- an `INFO` line naming the config path and the database file it resolves
  to, showing where your conversation history lives on first use;
- an `INFO` line when nothing will be embedded on write because no embedding
  provider is configured at all: session records are stored and replayed
  normally but are written without a vector. That is an ordinary setup, so
  it is not a warning. The message points to Engrava's embeddings guide;
- a `WARNING` when a provider is configured with `auto_embed` off: the
  configuration names a provider that a write never calls, so session
  records are written without a vector. The message points to Engrava's
  embeddings guide;
- a `WARNING` when the store has a default TTL configured: session records
  get an expiry from it, and Engrava's TTL cleanup keeps every record this
  adapter writes, because all of them are pinned, so session history never
  expires from the session (see "A store default TTL" below).

**An adapter reads the configuration file itself at open.** That read
gives the database path in its `INFO` line and its embedding and TTL
messages, and, for the LangGraph store, the expansion-budget refusal and
the `collapse_pool_factor` its ranking window uses. Engrava's
`from_config` then reads the file again to build the store, so a file
replaced while a store opens can leave those apart from the store that
opened. Leave a store's configuration file alone while the store opens.

**A store default TTL.** This adapter sets no expiry of its own; a store
default TTL (`ttl.default_ttl_seconds`) gives each new session record one
when it is written. Engrava's TTL cleanup keeps every record this adapter
writes, under both strategies (`archive` and `delete`), because all of them
are pinned. Engrava runs that cleanup through its own `engrava gc --expired`
command, and automatically when the host sets `ttl.check_every_n_operations`
to N > 0: Engrava then starts it on every Nth of the writes it counts,
which include each record this adapter inserts or updates; reads and
deletes are not counted. A
session's own reads never
consult a record's expiry: before and after a cleanup, `get_items` and
`pop_item` return an expired record like any other, so a TTL has no
visible effect on a session.

### Guarantees and limits

- **Ordering.** Within one `EngravaSessionStore` instance (not across
  instances or processes), the items of one `add_items` call are contiguous
  and in input order, and calls are ordered by when each one's keys were
  allocated on that instance (a synchronous step inside `add_items` itself),
  not by when the call was issued. Two calls issued in one order can still
  allocate their keys in the other, if the first to be issued has not
  reached that step yet when the second does. Nothing is promised across two
  instances writing the same session concurrently, and nothing is promised
  about topology: whether two processes may write one database file at all
  is the installed `engrava` core's own contract (see its
  `docs/concurrency.md`), not this adapter's.
- **Reads wait on writes.** A read runs inside the core's `suspend_auto_commit()`
  scope, which takes the store's write lock for the read's duration. The
  price: a read waits behind a slow write on the same store instance. The
  benefit: a read never observes the partial, about-to-roll-back state of a
  write that is still in flight.
- **Cancellation is Engrava's, not `SQLiteSession`'s.** The SDK's own
  `SQLiteSession` lets a cancelled mutation run to completion and then raises
  the cancellation. This adapter does not: cancelling a call propagates into
  the store, so a cancelled `add_items` may or may not have stored its items:
  nothing of it is stored if the cancellation landed before the commit
  (see the next bullet for a rollback that itself fails), stored if after.
  This and a clear the store refuses (below) are the two documented
  behavioural differences from `SQLiteSession`.
- **A failed batch write is all-or-nothing, up to the point it commits.** A
  failure before the commit (validation, an embedding call and so on) rolls the
  whole batch back, so nothing of it is stored. If that rollback itself
  fails, Engrava quarantines the store: nothing of the failed batch is
  durable, every later call that reaches the store raises Engrava's
  `ConnectionQuarantinedError`, and the store must be replaced. The
  quarantine does not stop `close`, which raises only for reasons of its
  own (see "The cost of a close that raises" above). A failure *after* the
  commit, in the store's own derived-records seam if you configured one,
  can still raise, with every item of the batch already durably stored. If you configure a producer for
  a store that also holds session history, give it a non-raising `on_error`:
  a caller that retries a failed run will otherwise write the same turn
  twice. From Engrava 0.8.0 that does not cover a damaged stored record: a
  derivation that meets one raises `CorruptRecordError` after the commit,
  whatever `on_error` says, and a retry then writes the turn twice too.
- **A clear the store refuses is undone whole.** `clear_session` deletes
  the session's items in one transaction. If the store refuses one of
  those deletes (a trigger that ignores it, or from Engrava 0.8.0 a refused
  retirement of a reflection the item fed), the transaction is rolled
  back, the call raises `SessionWriteVetoedError` and every item is still
  there. `SQLiteSession` has no such refusal to report. If that rollback
  itself fails, Engrava may quarantine the store as for any failed write
  (above), and the rollback's own error may reach you on its own, as the
  cause of `SessionWriteVetoedError`, or not at all.
  `pop_item` returns `None` when the store refuses its delete, as
  `SQLiteSession` does, and the item stays.
- **Collaborators run on this adapter's own background thread and loop, not
  the caller's.** An embedding provider, hook, or producer you configure is
  called from there, every time, including the open-time ordering read, not
  only the four `Session` methods. Two consequences follow. First, if a
  collaborator awaits (or calls) a `Session` method on the same store, or
  closes it, the call is refused with a typed re-entry error rather than
  deadlocking, since it would need the same lock the collaborator's own call
  already holds; opening any store from there is refused the same way.
  Second, an object your code created that is bound to *its* event loop (an
  `asyncio.Lock`, `Event`, or `Future` captured by a hook or producer, for
  instance) fails if that collaborator touches it from here instead:
  a loop-bound primitive does not work across loops no matter which one
  created it or which one last touched it.
- **A session's records are reachable through `recall(..., filters=...)`
  too**, on the metadata keys `kind` and `session_id` this adapter writes.
  That route can also return a record a host's own producer derived from one
  of these: a child that copied its source's metadata verbatim still
  carries the source's own `thought_id`, which no longer matches the
  child's own row. This adapter's own reads exclude that case; a plain query
  through `recall` does not draw the line for you.
- **Session metadata is not access control.** The namespace
  this adapter writes (the `kind` and `session_id` keys) is a query
  convenience, not authentication or access control. Any code with write
  access to the same Engrava store can write a record carrying this
  adapter's own `kind`, a chosen `session_id`, and a `thought_id` matching
  its own row, and `get_items`/`pop_item` will read it back as an ordinary
  item of that session, indistinguishable from one this adapter wrote
  itself. That is expected, not a gap to close: the namespace is a naming
  convention over a shared store, not a boundary around who may write
  under it. Treat the store itself, not this metadata, as the access
  control surface.

## Google ADK memory service

An Engrava-backed `google.adk.memory.BaseMemoryService`: replace
`InMemoryMemoryService` or `SqliteMemoryService` with one line and get
Engrava's retrieval (full-text, plus semantic search where the store is
set up for it, see "Semantic search needs embeddings" below) for
`load_memory`, `preload_memory` and every `Context` memory call, scoped by
ADK's own `app_name` and `user_id`.

```bash
pip install "engrava-integrations[google-adk]"
```

```python
from engrava_integrations.google_adk import EngravaMemoryService

with EngravaMemoryService.open("engrava.yaml") as memory_service:
    # pass memory_service to Runner(..., memory_service=memory_service),
    # or call its four methods directly.
    ...
```

Lifecycle, the two async usage patterns, the three failure classes, the
cost of a close that raises, and the background-work rule for
collaborators are exactly `EngravaSessionStore`'s own, described in full
above. This service shares the same bridge and the same contract.
Interrupt behaviour (`KeyboardInterrupt`, `SystemExit`) is the bridge's,
and is covered in full under "Failure handling" above; nothing about it differs here.

**What a memory keeps.** Only the **text** of the event or entry it came
from (its non-thought text parts, each exactly as written), plus its
role, author and time. Function calls and responses, inline or file data,
and thought parts are not kept. This is a deliberate difference from
ADK's own `SqliteMemoryService`, which stores the whole `genai.types.Content`:
Engrava's per-record metadata is capped at 64 KiB and rejects lists, and
text is what Engrava indexes. ADK's `preload_memory` puts every text part
of a memory into the prompt. With this adapter that is only the
non-thought text that was ever kept (from google-adk 2.14.0,
`SqliteMemoryService` also leaves thought parts out of the memories it
returns); `load_memory`, a
direct `search_memory` and the `Context` calls return the whole stored
entry, so the non-text parts `SqliteMemoryService` would return are
absent there too.

**Rewinds.** `add_session_to_memory` stores only the events a rewind left
live, as google-adk 2.14.0's own memory services do: an event that rewinds
to an invocation takes back that invocation's events, every event after
them and itself. A record an earlier call stored for an event a rewind
later took back is deleted, unless a live event of the session maps to the
same record; for an event without an id, that is the record stored under
the adapter's fallback id, which google-adk's own service, deleting by the
raw event id, leaves in place. The deletes and the writes are one
transaction: if the store refuses a delete, the call raises
`MemoryWriteVetoedError` and nothing of it is stored. If that rollback
itself fails, Engrava may quarantine the store as for any failed write
(see "A failed batch write is all-or-nothing" above), and the rollback's
own error may reach you as the cause of `MemoryWriteVetoedError`, in its
place, or not at all.
`add_events_to_memory` stores the events it is given, rewinds
included, as ADK's services do.

**Scope and its trust boundary.** Memories are scoped by `(app_name,
user_id)`; `session_id` tells one event apart from another with the same
scope but is not itself a search boundary: like ADK's own services, a
search sees every session of the user. The scope is stamped in metadata
under the `engrava_integrations` namespace, exactly like the OpenAI
adapter's own session items, and the same boundary applies: **this is a
query convenience, not access control.** Any code with write access to
the same Engrava store can write a record carrying this adapter's own
namespace, a chosen `app_name`/`user_id`, and a `thought_id` matching its
own row, and `search_memory` will read it back indistinguishably from a
memory this adapter wrote itself. Treat the store itself as the access
control surface.

**Idempotence and deterministic ids.** Every event and entry gets a
deterministic id, derived from its own identity fields (not its content)
when it already carries an explicit id, or from its content when it does
not. Adding the same session many times (ADK's own "a session may be
added multiple times") leaves one record per eligible event: an
unchanged re-add writes nothing, and a change to the same id's text,
author, timestamp or role replaces that one record. An entry-origin
`search_memory` result fed straight back into `add_memory` updates that
same record, since a returned entry's own `id` is the record's own key.
An event-origin result fed to `add_memory` instead, since that method
always writes entries, creates a separate entry record of its own.

**Queries are plain text.** `search_memory`'s query is lower-cased and
stripped of quotes, `*`, `^`, `:` and parentheses before it reaches
Engrava, so phrases, prefixes, column filters and grouping are not
honoured; a query is always bare-word OR matching. A query that is blank
after that transformation (`"*"`, `"()"`) returns no results and makes no
database call at all.

**Semantic search needs embeddings.** Like the OpenAI adapter's session
store, this service discloses at open whether anything will be embedded
on write (from its own read of the configuration file; see "Logged at
open" under the session adapter). A search embeds its query only with a provider configured
(and, from Engrava 0.8.0, a vector weight above 0), whatever `auto_embed`
says; this adapter passes no query vector of its own. With no provider
configured at all, no search uses vectors, not even ones an earlier
provider wrote. With a provider configured but `auto_embed` off, a write
never calls the provider: a *new* memory is written without a vector,
and an update leaves any vector a memory already has untouched, so a
memory whose text changes can be left with a stale one. Engrava's
embeddings guide covers providers, `auto_embed` and storing vectors
yourself.

**No deletion, and derivation does not run.** `BaseMemoryService` defines
no delete operation, and this adapter adds none. Find a user's records
with Engrava's own tools, filtering on `$.engrava_integrations.app_name`
and `.user_id`. Because every write runs inside this adapter's own
transaction, Engrava's derived-records producers configured on the store
do not run for memory writes (on-store hooks still do). Re-adding a
retained archived memory updates its content exactly as any other upsert
does, but never its lifecycle status: it stays out of `search_memory`
until restored with Engrava's own tools directly, not by re-adding it
here.

**A store default TTL.** This adapter sets no expiry of its own; a store
default TTL (`ttl.default_ttl_seconds`) gives each new memory record one
when it is written. Engrava's TTL cleanup keeps every record this adapter
writes, under both strategies (`archive` and `delete`), because all of them
are pinned. Engrava runs that cleanup through its own `engrava gc --expired`
command, and automatically when the host sets `ttl.check_every_n_operations`
to N > 0: Engrava then starts it on every Nth of the writes it counts,
which include each record this adapter inserts or updates; reads and
deletes are not counted. An expired
memory stays out of `search_memory`, before and after a cleanup, and adding
its session again does not bring it back: a changed memory has its content
updated, but its expiry stays as it was. It comes back when its expiry is
moved into the future with Engrava's own tools directly (its
`update_thought` with a later `expires_at`).

**Dreaming leaves these records alone by default.** Every record this
adapter writes is a `NOTE`-kind thought. Engrava's own dreaming
(consolidation) only clusters the thought types named in its
`cluster_allowed_types` setting, which defaults to `("OBSERVATION",)`,
so a store running with its default dreaming configuration never clusters
or reflects on these memories. A host that adds `"NOTE"` to its own
`cluster_allowed_types` opts these records into dreaming like any other
`NOTE`; this adapter does not set or override that configuration.

**Ranges.** `google-adk>=2.0.0,<3`, on the same `engrava>=0.7.2,<0.9` base
this package already declares. `SqliteMemoryService` first ships
in google-adk 2.11.0; this adapter's test suite uses it to compare write
semantics and returned shape.

## LangGraph store

An Engrava-backed `langgraph.store.base.BaseStore`: pass an `EngravaStore`
wherever LangGraph expects `InMemoryStore` or `PostgresStore`
(`graph.compile(store=...)`, `create_react_agent(..., store=...)`, a node's
`get_store()` or `runtime.store`) and get durable items, namespace
listing, structured filters and Engrava's retrieval (full-text, plus
semantic search where the store is set up for it) behind `get`, `put`,
`delete`, `search` and `list_namespaces`, synchronous or asynchronous,
from any thread.

```bash
pip install "engrava-integrations[langgraph]"
```

```python
from engrava_integrations.langgraph import EngravaStore

with EngravaStore.open("engrava.yaml") as store:
    # pass `store` to graph.compile(store=...) or create_react_agent(..., store=...),
    # or call its BaseStore methods directly.
    ...
```

Lifecycle, the two usage patterns (synchronous `batch`, asynchronous
`abatch`), the three failure classes, and the background-work rule for
collaborators are exactly `EngravaSessionStore`'s own, described in full
above. This store shares the same bridge and the same contract. A
synchronous `batch()` call additionally refuses, before doing anything
else, a thread that currently has a running event loop (use `abatch`
there instead), because blocking that loop would stall it.

**What an item keeps.** Its namespace, key and value as JSON (a value
is a mapping with string keys whose leaves are JSON scalars inside lists
and mappings), its creation and update times, and the text its indexed
fields produce, which is what Engrava searches. A value is capped by
Engrava's own 64 KiB per-record metadata limit (including this
adapter's own stamped fields); a larger value is refused, whole, before
anything is written. Tuples come back as lists and other mappings as
plain dicts.

**Scope is logical, not isolation.** A namespace lives in metadata, the
same way the OpenAI and Google ADK adapters' own scopes do: any holder of
the store file can read every namespace. For tenant isolation use a
separate store per tenant, not namespaces. Namespaces are limited to 32
labels.

### Differences from `InMemoryStore`

Each one is asserted by this package's own test suite.

- An update to an existing item keeps its original creation time.
- A search with no query orders by last-updated time (newest first),
  then namespace, then key, not insertion order.
- A namespace with no live item in it is never listed, even right after
  a `get` or a `delete` touched it.
- Under a structured filter's comparison operators (`$gt`, `$gte`,
  `$lt`, `$lte`), a missing field, a `None` value, a non-numeric value,
  or a boolean never matches; `InMemoryStore` would raise, or (for a
  boolean) silently convert it to `0.0`/`1.0`.
- Ranking order and scores under a text query are Engrava's own fused
  scores, not cosine similarity, and are only comparable within one
  search call.

**`index=False` is not "no embedding."** It keeps an item out of ranked
results, but it does not stop Engrava embedding the item's placeholder
text on write when a provider is configured and `auto_embed` is on. Like
the other two adapters, the store discloses at open whether anything
will be embedded on write (from its own read of the configuration file;
see "Logged at open" under the session adapter); with a provider
configured but `auto_embed`
off, a put over a live item leaves any vector it already has untouched.

**No per-item TTL.** `supports_ttl` is `False`: a `put(..., ttl=...)`
raises, and `refresh_ttl` is ignored. The *store's own* default TTL, if
one is configured, still applies, as described next.

**A store default TTL.** This adapter sets no expiry of its own; a store
default TTL (`ttl.default_ttl_seconds`) gives each new item one when it is
written. Engrava's TTL cleanup keeps every record this adapter writes,
under both strategies (`archive` and `delete`), because all of them are
pinned. Engrava runs that cleanup through its own `engrava gc --expired`
command, and automatically when the host sets `ttl.check_every_n_operations`
to N > 0: Engrava then starts it on every Nth of the writes it counts,
which include each record this adapter inserts or updates; reads and
deletes are not counted. An expired
item is absent from
`get`, `search` and `list_namespaces`, before and after a cleanup. Its row
stays in the database until a `put` or `delete` over it, and a `put` over
it creates a fresh item, with a fresh default expiry, in its place.

**Deletion is physical,** though Engrava's own audit journal, when the
store has one, still holds its history; to run without one, set
`journal: enabled: false` in the host's own Engrava config. **A row
whose stored `metadata_json` is not JSON at all** (stray text such as
`not valid json at all`) is skipped by every read rather than failing
it: a `get`
of it returns `None` and names it in the batch's one aggregated
warning; `search` and `list_namespaces` exclude it in their own query,
before anything is decoded, and log nothing for it. A `put` over
such a row (which replaces it: a delete, then an insert) or a delete of
it replaces or removes the row without error, as for any other row (a
delete the store refuses raises `StoreWriteVetoedError`). The one
exception is Engrava 0.7.2 with the store's audit journal enabled: the
core must rebuild the row's before-image for the journal, cannot, and
the write fails. From Engrava 0.8.0 the core deletes such a row as a
repair, and its journal entry names the damaged column. Other damage is not covered by this
and can behave differently or fail a read or a write: an empty
`metadata_json`, JSON that only SQLite rejects (a `NaN` member, say), a
`provenance` column the core cannot read, or text that is not valid
UTF-8. A damaged row that
nothing writes over needs operator repair outside this adapter if it
must stay fully readable.

**Derivation does not run, and dreaming leaves these records alone by
default.** Every write runs inside this adapter's own batch
transaction, so Engrava's derived-records producers configured on the
store do not run for it (on-store hooks still do). Every record this
adapter writes is a `NOTE`-kind thought; Engrava's own dreaming
(consolidation) only clusters the thought types named in its
`cluster_allowed_types` setting, which defaults to `("OBSERVATION",)`,
so a store running with its default dreaming configuration never
clusters or reflects on these items. A host that adds `"NOTE"` to its
own `cluster_allowed_types` opts them into dreaming like any other
`NOTE`; this adapter does not set or override that configuration.

**Search cost and ranking.** One candidate statement per search scans,
decodes and filters every item in the namespace prefix regardless of
page size; with a query, Engrava's vector arm, when it runs (an
embedding provider is configured, and from Engrava 0.8.0 the vector
weight is above 0), also scores at most every stored embedding of the
live, indexed records in the prefix (a record can have more than one).
There is never a per-item statement.
The ranking window passed to Engrava's `recall` is the smallest of the number of indexed candidates, 50 (one arm's own
default pool; a larger window would let each of the full-text and
vector arms return that many candidates too, not only a combined 100),
and 935 divided by the host's own configured `collapse_pool_factor`.
On a store with neither an
FTS table nor an active vector arm, Engrava's own fallback still ranks
eligible items instead of degrading every result to unranked: every
item this adapter writes has the same priority, so they all share one
fallback score, in the order Engrava's own fallback returns them. When
the vector arm runs but the store has no FTS table and no stored
vectors, the arm finds nothing, so every eligible item comes back
unranked, in the order a search without a query returns them.

**A store whose search settings could exceed this adapter's own binding
budget is refused at open,** naming the settings, as the adapter's own
read of the configuration file gives them (see "Logged at open" under the
session adapter). The default
configuration is well inside it. This only matters if graph expansion
has been tuned well beyond its defaults; most configurations never reach
it.

**Ranges.** `langgraph-checkpoint>=2.1.0,<5` (the package that ships
`langgraph.store`), on the same `engrava>=0.7.2,<0.9` base this package
already declares. The full orchestration package (`langgraph`) and
`langgraph-prebuilt` are not runtime dependencies of this extra; only
this project's own tests need them, to run a real compiled graph.

## What belongs here, and what does not

`engrava-integrations` owns the framework-interface seam: library adapters
implementing a framework's own memory interface (LangGraph `BaseStore`, Google
ADK `BaseMemoryService`, OpenAI Agents SDK `Session`, CrewAI, LlamaIndex).
Installable bundles for agent hosts (the harness seam) are not part of this
repository. `engrava-mcp` owns the tool seam.

"Integrations" is a wide word, so that split is checked rather than merely
stated: [`docs/seam-boundary.md`](https://github.com/sovantica/engrava-integrations/blob/main/docs/seam-boundary.md) holds the canonical
wording and `make gate` fails if this file stops carrying it.

Two boundaries follow from it:

- **An adapter translates; it does not decide.** Retrieval behaviour is not
  re-tuned per framework here, and this repository never becomes a second
  implementation of memory.
- **The dependency runs one way.** This package depends on `engrava` at a
  version range (`engrava>=0.7.2,<0.9` today); `engrava` never depends on it.
  If an adapter needs something new from `engrava`, that is a change to
  `engrava`, not a reach into its internals.

## Repository shape

| | |
|---|---|
| Unit of distribution | a PyPI package with per-framework extras: `pip install engrava-integrations[openai-agents]` |
| Base install | the shared core only; **no framework package is a base dependency** |
| Branching | work goes into the open `release/vX.Y.Z` branch; `dev` triggers the release and `main` follows it by forward merge |
| License | MIT |

The base install stays deliberately thin: each framework's package tree arrives
only with the extra that asks for it.

## Compatibility

This section records what was exercised when a version was released: for each axis, its floor and
the highest version its declared range admitted at the time. A version published later inside a
declared range is unverified until a release exercises it. `pyproject.toml` is authoritative for
the ranges; this section reports them. `State` is `tested`, `unverified` or `broken`.

### 0.1.1

| Axis | Declared range | Floor exercised | Highest exercised | State |
|---|---|---|---|---|
| engrava | >=0.7.2,<0.9 | 0.7.2 | 0.8.1 | tested |
| openai-agents (`[openai-agents]`) | >=0.22.0,<0.24 | 0.22.0 | 0.23.1 | tested |
| google-adk (`[google-adk]`) | >=2.0.0,<3 | 2.0.0 | 2.17.1 | tested |
| langgraph-checkpoint (`[langgraph]`) | >=2.1.0,<5 | 2.1.0 | 4.4.2 | tested |

- Python: 3.11, 3.12, 3.13, 3.14
- Format identifiers: OpenAI Agents session mapping 1; Google ADK memory mapping 1; LangGraph store mapping 1
- Deprecated extras: none
- Notes: Patch release: a missing embedding provider is logged at INFO instead of WARNING, and the README is fixed for the PyPI page.

### 0.1.0

| Axis | Declared range | Floor exercised | Highest exercised | State |
|---|---|---|---|---|
| engrava | >=0.7.2,<0.9 | 0.7.2 | 0.8.0 | tested |
| openai-agents (`[openai-agents]`) | >=0.22.0,<0.24 | 0.22.0 | 0.23.1 | tested |
| google-adk (`[google-adk]`) | >=2.0.0,<3 | 2.0.0 | 2.16.1 | tested |
| langgraph-checkpoint (`[langgraph]`) | >=2.1.0,<5 | 2.1.0 | 4.3.2 | tested |

- Python: 3.11, 3.12, 3.13, 3.14
- Format identifiers: OpenAI Agents session mapping 1; Google ADK memory mapping 1; LangGraph store mapping 1
- Deprecated extras: none
- Notes: none

## Contributing

Read [CONTRIBUTING.md](https://github.com/sovantica/engrava-integrations/blob/main/CONTRIBUTING.md) first, in particular `make install`,
which installs the development dependencies and this repository's git hooks, and
`make check`, which runs the full local gate.

## License

MIT. See [LICENSE](https://github.com/sovantica/engrava-integrations/blob/main/LICENSE).
