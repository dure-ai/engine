# Code conventions

These are the conventions for code in this repository, for people and agents alike. Review comments link to the section they rely on. [CONTRIBUTING.md](CONTRIBUTING.md) covers the workflow; this file covers the code.

A rule can be broken when there is a reason. Write the reason in a comment next to the code, or in the PR description when it is about the change as a whole.

## Layers and dependency direction

The package `dure_mem` has five layers. Imports point one way:

```text
adapters → app → domain ← ports ← infra
```

- **`domain/`** holds values and pure rules.
- **`ports/`** holds the roles (`Protocol`s, or `Callable` types for a single operation) for everything outside the process: the database, the LLM, the embedder, the clock.
- **`app/`** holds the use cases. One service does not call another. Pure logic that two services share goes in `domain/`; a shared step that touches the store goes behind a port. For example, automatic approval does not call the decision service; it calls the store's release-publishing port.
- **`infra/`** implements the ports.
- **`adapters/`** (the MCP server, the CLI) parse input, check access and call `app/`.
- **Wiring happens in one place**: the entry points build the concrete objects and inject them. Tests use fixtures for the same job.
- **SQL runs only inside `infra/postgres/`.**

Allowed imports inside `dure_mem`:

| Module | May import |
|---|---|
| `domain/` | `errors` |
| `ports/` | `domain/`, `errors` |
| `app/` | `domain/`, `ports/`, `errors`, and `anyio` |
| `infra/` | `domain/`, `ports/`, `errors`, `config` |
| `adapters/` | `app/`, `ports/`, `domain/`, `errors` |
| Entry points (`adapters/mcp/server.py`, `adapters/cli.py`) | every layer, `config`; they wire `infra/` into the rest |
| `config.py` | `domain/`, `errors` |
| `errors.py` | nothing; it uses only the standard library, so every layer may import it |

`domain/`, `ports/`, `app/` and `errors.py` use no third-party packages, with one exception: `app/` may import `anyio`. It is the async runtime the whole stack already runs on, and a use case needs it to shield a step from cancellation and to hand a blocking call off the event loop. The layer test enforces this table as written; when a rule gets in the way, change the table and the test together in their own PR.

## Identity and access

- **Identity comes from the token only.** The server looks up the token by its digest and reads the org, team and role from its own principal records. Headers, tool arguments and client info never name the caller.
- **Request input cannot widen access.** A scope or owner sent in a request is checked against the caller and rejected when it does not match. Repositories take the caller and apply the scope filter themselves, including on lookups by id.
- **Fail closed.** A tool with no access rule is rejected, not run. When an argument selects between two rules, the default is the stricter one and only an exact match selects the looser one.
- **Check access before work.** Scope and role checks finish before any store call, and no code path skips them.
- **Do not use `assert` for access or safety checks.** `python -O` removes it. Raise instead.
- **Missing and hidden look the same.** A caller who may not see a record gets the same answer as for a record that does not exist.
- **Tokens are stored as digests only.** The plaintext is shown once when it is issued and is never logged or kept.
- **No secrets in output.** Tokens, passwords and connection strings with credentials stay out of logs, reprs, error messages and tracebacks. Mark such fields `field(repr=False)`.
- **Authentication failures are generic to the caller.** The caller gets a plain 401. The reason goes to the security log (see [Logging](#logging)) in the message text.

## Functions and classes

A module is already a namespace, so the default is a function. Use a class, usually `@dataclass(frozen=True)`, when one of these holds:

- **Values must be created and carried together**, and handling them apart lets them drift. A token's plaintext and its digest come from one constructor, so nothing can hash them differently.
- **Several functions share one rule** (a format, a prefix, an algorithm) and are used in more than one place.
- **A value must be hidden** from reprs and logs.
- **An invariant must hold from construction.** Check it in `__post_init__` or a named constructor such as `ScopeRef.team(...)`, so an invalid value cannot exist.
- **Data decides behavior.** Rows as frozen dataclasses in a `Mapping` read better than an `if`/`elif` chain, and a test can compare the table with the spec.
- **Implementations with several methods are swapped.** Define a `Protocol` (see [roles](#collaboration-responsibility-and-roles)).

A class is too much when:

- Every method is a `@staticmethod` and there is no state. Use a module.
- It has `__init__` and one other method. Use a function.
- It only forwards to another call, such as a factory that returns `Thing(arg)`.
- It is a pure transformation from input to output.

Keep values immutable: frozen dataclasses, tuples, `frozenset`, `MappingProxyType` for module-level tables. Do not expose mutable public attributes.

### Where a helper goes

- **Used by one class only**: a private method of that class (`_name`), a `@staticmethod` if it does not use `self`. The owner of the rule stays visible and no public name is added.
- **Used in two or more places**: a public module function.
- **"So it can be tested on its own" is not enough.** Test through the public method with a fake when you can.
- A stateful class with one private `@staticmethod` is fine. A class that is only static methods is not.

When unsure, ask: if one of these values changed without the other, what would break? If something would, keep them together.

## Collaboration, responsibility and roles

Look at how the parts work together before looking at each part.

- **Collaboration** is the flow of calls that reaches one goal. Write it in one line, such as `BearerAuthMiddleware → TokenVerifier.verify → TokenLookup`. If it does not fit in one line, responsibilities are mixed.
- **Responsibility** is what one object or function knows and does in that flow. The side that holds the state makes the decision (tell, don't ask): code that pulls `revoked_at` and `expires_at` out of a row to compare them may belong with the row, where the layer rules allow it.
- **A role** is a slot where implementations can be swapped. It is a concept, and every implementation of a role keeps the same contract. Give it the lightest form that fits:
  - **One operation**: a `Callable` type, such as a clock `Callable[[], datetime]`, a transport function or a ledger sink. Any function can fill it.
  - **One operation whose arguments need names**: a `Protocol` with only `__call__` (a callback protocol), which is still a named `Callable`. For example, `Transport.__call__(self, url, headers, body, timeout)`.
  - **Several methods and two or more implementations**: a `Protocol`. The ports at outside boundaries are this kind.
  - **An abstract base class** only to share implementation, to check with `isinstance` at runtime, or to refuse instances with missing methods.
  - **One implementation**: no separate type; take the concrete class, and extract a `Protocol` when a second implementation appears.

SOLID refines these choices. Apply it the Python way, and in a review say what breaks and why rather than naming the principle.

- **Single responsibility**: one reason to change. Split when there are two; a function or private method is often enough.
- **Open-closed**: a new case is a new row in a data table. Build inheritance or plugins only when there are three or more real cases.
- **Liskov substitution**: a fake or replacement keeps the real contract, or the tests lie. Check it with a static assignment and a contract test run against each implementation.
- **Interface segregation**: size a role (`Protocol` or `Callable`) by what its callers use; a single operation is a `Callable`. Split read and write paths when their callers differ.
- **Dependency inversion**: only at outside boundaries. `app/` depends on `ports/`; pure internal functions stay concrete.

In Python, that means:

- A responsibility without state is a function.
- When a principle and simplicity disagree, choose the simpler code.

## Abstractions

Every layer of indirection costs the reader a step, and a wrong abstraction is harder to undo than duplication. Keep an abstraction when:

- **It is an outside boundary**: the database, an LLM, an embedder, HTTP, the clock, randomness, files. These are ports, implemented in `infra/` and injected.
- **There are two or more real implementations**, existing or planned, such as a fake and a real LLM.
- **Several places use a rule that breaks if they disagree**, such as the token digest, scope names or error codes. Move it to one place as soon as the second user appears.
- **It hides a decision that will change**, such as a token format, a price table or a retry policy.

Remove it when:

- There is one implementation, none is planned, and the only reason is testing that the existing ports already allow.
- It does nothing: a pass-through method, a one-line factory, a renamed alias.
- A boolean argument switches its behavior per caller. Split it into two functions.
- It inherits only to reuse code. Use composition unless it is a real is-a relationship.
- It leaks: callers must know an unwritten precondition, such as "the connection must be in autocommit". Check the precondition at construction or move the boundary.
- It generalizes before the second use. Two copies are fine; merge on the third, or as soon as the copies must not drift.
- It is a setting that never changes. Use a constant.

When an abstraction stays:

- **Name it after the domain, not the vendor**: `LlmPort`, not `SolarPort`.
- **Keep the interface small.** Remove methods nobody calls.
- **Abstractions live in `domain/` or `ports/`, implementations in `infra/` or `adapters/`.**
- **Let the type checker prove that fakes match the port.** Passing the fake where the port type is expected, such as `TokenVerifier(lookup=MemoryTokenStore().find_token)` with `lookup: TokenLookup`, is enough. Only when no such place exists, add `_: LlmPort = FakeLlm()` to a test.
- **Do not let two abstractions do the same job.** Merge them.

## Control flow

- **Use `match` when the branch depends on the count or the shape of a value.**

  ```python
  match headers:
      case [header]:
          ...
      case []:
          raise AuthFailure("TOKEN_MISSING")
      case _:
          raise AuthFailure("TOKEN_INVALID")
  ```

- **Put guard clauses first**, raising or returning early, so the main path reads once from top to bottom.
- **A validation has one exit.** Collect every problem and raise once, so "lists every problem" stays true.
- **Remove checks that do not change the result.** If a later step rejects the same input anyway, the earlier check only saves work; keep it only with a comment that says so.
- **Group conditions that lead to the same result.**
- **Keep pure parsing apart from stateful work.** Parsing a header or an argument is a private function; looking up a store is another step.
- **Write what you mean.** Use `x is None` when `None` is the case, not truthiness. `x and f(x)` and `f(x) if x is not None else None` differ on `""`, `0` and `[]`.
- **Dispatch through data, not string comparison.** An `if`/`elif` chain over command names silently does nothing when a branch is missing; `set_defaults(handler=...)` or a dict of handlers cannot.

## One source of truth

- **Each list lives in one place.** A table name, a scope name or a field written in two places will drift. Derive the other uses from the one place.
- **Derive runtime values from types.** Declare `Role = Literal["member", "reviewer", "admin"]` once and get the values with `typing.get_args(Role)`, instead of writing a second tuple.
- **Write policy as data.** A table of rules is easier to read, extend and compare with the spec than rules spread through statements.
- **Prefer the standard library and the libraries already in use** over hand-written code: `dict_row` or `class_row` instead of building rows by position, `conninfo` instead of parsing URLs, `importlib.util.resolve_name` instead of slicing module names.
- **Tests are the exception.** A test states its expected values on its own; see [Tests](#tests).

## Database

- **Always bind parameters.** Never format values into SQL. Compose identifiers with `psycopg.sql.Identifier`.
- **One query over a loop of queries** when the database can do the set operation, for example with `unnest`.
- **Keep transactions short.** Do not hold a transaction or a connection while waiting on an LLM or another network call.
- **Per-request settings use `SET LOCAL`.** Session settings are only for values that are the same for every request.
- **Read rows by name**, with `dict_row` or `class_row`, not by position.

## Errors

- **Catch by class.** When failures differ by exception class, use one `try` with several `except` clauses. Do not tell them apart by message text.
- **Catch the documented base class** for a failure, not the one subclass you happened to see. For example, a transport failure in `httpx2` is any `httpx2.RequestError`, not only the `ConnectError` a test happened to raise.
- **Never send raw exception text to a caller.** An unexpected exception becomes a generic message to the caller and a line in the server log; [Logging](#logging) says when that line may carry a traceback.
- **Keep caller errors and server bugs apart.** A bug in our code must not come back as `INVALID_ARGUMENT`.
- **No secrets in messages.** When a library's message can contain one, drop it with `raise ... from None` and keep the useful fields (such as `sqlstate`) on our own exception. Do not redact by replacing the secret in the text; it misses copies and garbles the rest.
- **Do not swallow errors.** Log or re-raise. A failure that cannot be handled reaches the caller as an error, not as a default value.
- **Bound every wait and retry.** A server-provided delay such as `Retry-After` is clamped to a maximum.
- **Command-line tools catch expected errors** and exit with a short message and a documented exit code. A traceback is for bugs only.

## Logging

### Print or log

- **Only the two commands print**: `adapters/cli.py` and `adapters/mcp/server.py`. Standard output is a command's result; standard error is the one-line reason before it stops with a documented exit status. Everything else in the package logs. ruff's `T20` enforces it, in `tests/` as well, with a per-file ignore for those two files. `scripts/` is exempt as well: a script is a command, and what it prints is its result.
- **`dure-serve` also logs the reason it prints** when it stops before serving, at ERROR, so the line has a time and a level in the journal. It is the same text on the same stream, so the log holds nothing the printed line does not. The reason is text the command wrote for the operator: a setting that cannot be read, a role the database check refused, a failed connection, or a fixed sentence when the HTTP server could not start. Two of these need an exemption from the rules under [Content](#content), because the line logs their message: the settings' `ValueError`, and `DbConnectError`, whose message can end with the driver's text about the host. Neither can quote a row. A new reason passed to `_stop` must meet the same test.

### Setup

- **One function configures logging**, `configure_logging` in `adapters/mcp/server.py`, and `dure-serve` calls it before anything else, so every line it writes has the one format. Left to the server's construction, the root logger would be configured by the MCP SDK, which does so when it finds no handler there.
- **One handler, on the root logger, writing to standard error.** No file or network handler: the host keeps the stream (systemd's journal, a container's log).
- **Libraries log at WARNING; the engine at the `DURE_LOG_LEVEL` setting** (default INFO). `dure_mem` and `uvicorn` follow the setting. The root logger is at WARNING, and no other logger is given a level.
- **Nothing else configures logging**: no handler, level or `basicConfig` in a module, and the `dure` operator commands configure none.

### Naming

- **`logger = logging.getLogger(__name__)`** at the top of the module.
- **A named channel** is a logger with a fixed name that an operator can select or route on its own. These are all of them:

  | Channel | Variable | What it carries |
  |---|---|---|
  | `dure_mem.security` | `security_log` | Authentication failures, with the reason code and the token id, and token checks that could not run. |
  | `dure_mem.http` | `http_log` | Requests the entry refuses or cuts off: the request cap and the time limit. |

  A new channel is added to this table and to the deployment guide in the same change.

### Levels

| Level | Meaning |
|---|---|
| DEBUG | Detail for someone reading the code. Off by default. |
| INFO | Lifecycle: the server started or stopped, the pool closed. |
| WARNING | A failure the engine handled, or a degraded mode: a retry, a refused request, a setting that turns a protection off. |
| ERROR | A row that could not be written, an outcome that is unknown, or a bug. |

- **No line per request on the success path.** The proxy keeps the access log.

### Content

- **Fields go in the message text as `key=value`**, never only in `extra`: the format writes the message, and `extra` would be dropped.
- **Pass arguments, do not format**: `logger.warning("... limit=%s", limit)`, not an f-string.
- **`%r` for any string a client or a provider chose**, such as a path or a model id, so a newline in it cannot start a second line.
- **Never log** recorded text, a prompt or a model's answer, a token, a connection string, or a database driver's message. A driver's message about a statement can quote the values of a row. The one exception is the driver's text about a failed connection in the reason `dure-serve` logs when it stops before serving (see [Print or log](#print-or-log)).
- **For an exception, log its class name and, when it has one, its sqlstate; not `str(e)`.** This rule does not apply to an error type whose message every raiser builds only from fixed text plus codes and identifiers (an error code, a role or table name, a purpose, a number the engine measured). Such a type derives from `errors.LogSafeError`, and its message may be logged. To add a type, derive it from that class and add it to the list in `tests/test_log_safe_errors.py`; this document does not list them.
- **A store error is not such a type.** Nothing holds every place that raises one to that test, so log its class and sqlstate. The driver's error can also be its cause, which matters for the next rule.
- **A traceback (`exc_info`, `logger.exception`) only where no exception in the chain can carry recorded text**: the chain includes each `__cause__` and `__context__`. Where one can, log the class name and say what failed.

### Request id

Every line logged while the app handles a request carries that request's id, and one logged in a run of work that has no request carries the run's. A line has `-` in the id's place when it is written outside both: at startup, or by the HTTP server before the app has the request (a request it cannot parse) or after the app has answered it. Such a line of the HTTP server's can instead carry the id of an earlier request on the same connection, when that request had a body larger than the server's read buffer; no line of the engine's own does. When the request cap refuses many requests in a short time it writes one line for all of them, with their count, under the id of the request that caused the line.

- **The proxy makes the id** (nginx's `$request_id`) and sends it in `X-Request-Id`; it never passes on a value from the client. The outermost of the app's middlewares puts it in the context variable `ports.request_id.REQUEST_ID`.
- **The engine accepts only 32 hex characters.** A missing header, two headers, or any other value is replaced with an id the engine makes. So the engine does not rely on the proxy: whatever sent the request, nothing but 32 hex characters reaches a log line through the id.
- **The id stays set when the app raises**, so the line the HTTP server then writes about the exception carries it.
- **A filter on the handler adds the id to each line**, not a filter on a logger: a logger's filter does not see a record that propagates up from a child logger.
- **Work outside a request sets an id of its own at its start**, with `ports.request_id.run_id`, replacing any it inherited: an asyncio task copies the context it was created in, so a run started from inside a request would otherwise log under that request's id. The id has the kind of work as a prefix (`retry-...`, `job-...`), which a request's id never has.
- **The id is not sent back to the caller in 0.1**, with an answer of any status.
- **The id does not replace the fields of a line.** A line about a record still names the record id, the org and the purpose: a record can be worked on long after its request ended, and the record id is what joins those lines.

### Records and logs

- **Audit, decision and ledger rows are the record.** A log line does not repeat what a row holds.
- **Log when a row could not be written**, at ERROR, with the fields the row would have held that are safe to log.
- **A log line cannot be deleted by a targeted delete**, which is why recorded text stays out of it.

### Testing log lines

- **Read log lines with `caplog`, filtered by logger name**, and check `getMessage()` and `exc_text`.
- **Each ERROR line has a test** that reaches it.
- **A test that nothing leaks first shows that its input would have leaked**, as the Tests section below asks of every such test.
- **The tests of the setup itself read standard error with `capsys`**: configuring replaces the root's handlers, pytest's among them. `tests/conftest.py` undoes the configuration after every test.

## Configuration

- **Read environment variables in one place**, the settings module, into frozen settings objects. Pass the objects; do not read `os.environ` elsewhere.
- **Treat an empty variable as unset.** `os.environ.get(name)` returns `None` when the variable is unset and `""` when it is set but empty, and libraries often read `""` as "use the defaults". Normalize with `or None`.
- **A missing required variable raises an error that names it**, not a bare `KeyError`.
- **Validate at construction.** `__post_init__` checks the values, so settings built in code follow the same rules as settings read from the environment.
- **Reject numbers that are not finite.** `float("nan")` parses and then compares false with everything, which quietly disables a limit.
- **Group many constructor arguments** into a frozen settings object.

## Tests

- **Write expected values in the test.** Do not import them from the code under test: if both use the same constant, removing an item from it changes the code and the test together and nothing fails.
- **An assertion must fail when the code is wrong.** Break the code on purpose (remove the check, change a rule) and run the test before you trust it.
- **Check that the input exercises the case.** A test that a password is hidden first asserts that the library's own message does contain it.
- **One case per test.** Use `pytest.mark.parametrize` instead of a loop, so a failure names its case.
- **One fact per assertion.** `assert a and b` does not say which part failed.
- **The name says what is checked**, and the body checks exactly that.
- **Cover failure paths and edges**: missing and empty input, an empty list, a row that already exists, concurrent calls, the inputs on each side of a limit.
- **Cleanup must not hide the original failure.** Put setup and teardown in a `yield` fixture, where pytest reports a teardown error apart from the test's own failure.
- **Assert the items you care about**, not a total count that breaks when an unrelated one is added.
- **Do not import from `conftest.py` or from another test module.** Shared helpers go in a plain module under `tests/`.
- **Test-only fakes live under `tests/`**, unless the product uses them.

## Comments and the public repository

This repository is public.

- **Comments say why, not what.** Do not describe what the code used to be, and do not write status notes such as "so far" or "until X lands".
- **A comment must match the code.** Update or remove it in the same change.
- **A reader with only this repository must be able to follow it.** When a rule comes from a design document outside the repository, state the rule rather than citing a section number.
- **Write comments, docstrings, names and messages in English.**
- **Migration SQL (`sql/*.sql`) follows the same rules**: English comments, rules instead of outside section numbers, no names or dates. SQL taken from a design document has its comments translated when it is added.
- **Leave out people's names, dates, costs, internal links, secrets, raw tokens and database files**, in code, comments, tests, fixtures and commit messages.
