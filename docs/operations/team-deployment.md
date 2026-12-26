# Team deployment

How to run one engine for a team on a shared host: the engine on the loopback address, a TLS reverse proxy in front
of it, and one token per person.

```text
client ──https──▶ nginx (TLS, :443) ──http──▶ engine (127.0.0.1:8000) ──▶ Postgres
```

## What this setup guarantees, and what it does not

- **The engine is reachable only through the proxy.** It binds to `127.0.0.1`. Plain HTTP is never served: the
  proxy closes a port 80 connection for the engine's name without answering, and does not redirect, because a client
  that follows a redirect has already sent its token in clear.
- **Identity comes from the bearer token alone.** The proxy forwards a fixed list of headers and drops every other
  one, so `Forwarded`, `X-Forwarded-*`, `X-Real-IP`, `X-Remote-User` and cookies never reach the engine. The engine
  does not read them either.
- **Token text stays out of the logs** when the token is sent the supported way, in the `Authorization` header. See
  [Logs](#logs) for the one case the proxy cannot cover.
- **A token proves who holds it, not that a person approved anything.** A person who puts their token into an agent
  makes the agent's calls look like their own. Give each person their own token, and give agents tokens without
  `memory:decide` where that fits the team's work.

## Settings

The engine reads these from the environment. An empty variable counts as unset.

| Variable | Default | On a team deployment |
|---|---|---|
| `DURE_DB_URL` | required | The `dure_app` role's connection string. `dure-serve` refuses to start with any other role. |
| `DURE_PORT` | `8000` | The loopback port the proxy forwards to. |
| `DURE_ALLOWED_HOSTS` | unset: only loopback `Host` headers are accepted | The name the proxy forwards as `Host`, for example `mem.example.com`. Lowercase, no scheme and **no port**, comma-separated if there are several: the template forwards nginx's `$host`, which never carries a port, even when clients connect on a port other than 443. Once set, only these are accepted; any other `Host` gets 421. |
| `DURE_ALLOWED_ORIGINS` | unset | `https://mem.example.com`. Only `https://` origins are accepted. Unlike the host, an origin **keeps a port other than 443** (`https://mem.example.com:8443`), because a browser sends it that way. A request with another `Origin` header gets 403; a request without one, as MCP clients outside a browser send it, is not checked for it. Needs `DURE_ALLOWED_HOSTS`. Left unset while `DURE_ALLOWED_HOSTS` is set, no origin is allowed: any request that carries an `Origin` header gets 403. |
| `DURE_MAX_REQUEST_BODY_BYTES` | `4194304` (4 MiB) | Keep `client_max_body_size` in the proxy the same. Above it: 413. |
| `DURE_REQUEST_TIME_LIMIT_S` | `120` | Keep `proxy_read_timeout` in the proxy above it. After it: 504 `{"error": "timeout"}`. Keep it well above 5: a model call is not started with less than 5 seconds (chat) or 2 seconds (embedding) left before the limit, and `dure-serve` logs a warning at startup for a limit of 5 or less, which would refuse every chat call. |
| `DURE_MAX_CONCURRENT_REQUESTS` | `128` | The requests the engine admits at once. Above it a request is answered 503 `{"error": "unavailable"}` with `Retry-After: 1` at once, before its token is checked. Keep it above the team's busiest burst (the default is sized for about 10 people with 2 agents each, bursting to 80 requests). `/healthz` is never counted or refused. |

Neither `DURE_ALLOWED_HOSTS` nor `DURE_ALLOWED_ORIGINS` takes `:*`. The MCP SDK matches an entry ending in `:*`
only when the header carries a port, so it would refuse the usual portless request; `dure-serve` refuses such a
setting at startup.

Without `DURE_ALLOWED_HOSTS` the engine answers every request that comes through the proxy with 421: on the
loopback address the MCP SDK accepts only loopback `Host` headers, to protect against DNS rebinding.

**What the time limit stops, and what it does not.** It ends the caller's wait, and the work where it can:

- A tool call answers 504 at the limit, and the tool is cancelled at its next wait: an open transaction rolls back,
  and a commit already under way finishes, so what it committed stays committed. `memory_record` ends its hold on a
  text it has stored, so the same text sent again picks it up at once. Two rows are written even after the cancel,
  because the attempt they record has already happened: the audit row of a refused call and the ledger row of a paid
  model call. So is a paid call's cost in [the cost cap](#the-llm-cost-cap), just before its ledger row. Each write is
  shielded, within a limit derived from the pool's settings: the checkout timeout, the statement timeout of each
  statement it runs, and 5 seconds for its commit, so 40 seconds for an audit row or a cost and 70 seconds for a ledger
  row with the defaults. A slow but healthy write is kept; only one that stalls past all of that is dropped, and the
  engine logs it.
- A model call is cancelled with its request. Once its request body has been sent whole, the provider may bill it,
  so it is charged its reservation, as an estimate, and its ledger row is written; a call cancelled before that,
  while it waits for a slot, connects or between 429 retries, is not charged.
- A model call is not started when less than 5 seconds (chat) or 2 seconds (embedding) are left before the limit,
  and a 429 is not retried when the wait would leave less than that, so the call is not sent with seconds left only
  to be cut off and charged for no answer. That call is not charged, and each such refusal is logged; a call made
  earlier in the same request, such as the extraction before judging, keeps its charge.
  `memory_record` then answers `NOT_ENOUGH_TIME`, which the client may send again: the text is stored, and the same
  call sent again takes its record over at once. `memory_recall` answers `NOT_ENOUGH_TIME` too, before it has read
  anything, when its query embedding is refused this way.
- When its query embedding fails for another reason, `memory_recall` answers `EMBEDDING_UNAVAILABLE`, again before
  it has read anything. It is retryable after a rate limit or any other provider error, including a 4xx such as a
  revoked key, which a retry does not fix. It is not retryable when the embedding was refused by the cost cap or the
  provider's answer was unusable. Once a day's spending reaches [the cost cap](#the-llm-cost-cap), every recall fails
  this way until the next UTC day; `memory_record` meanwhile answers `queued_for_judging`.
- A slow token lookup is cancelled at the limit too. The 504 is sent once its database connection is rolled back,
  or closed, within 5 seconds, and given back to the pool.

So a 504 does not mean nothing happened. A client must not send a write again after a 504 without first checking
whether the first one took effect.

## The engine

`dure-serve` starts the engine: one process, bound to `127.0.0.1` on `DURE_PORT`. Before it serves, it checks
that `DURE_DB_URL` connects as the restricted `dure_app` role. It stops before serving with:

- exit status 2 when a setting is missing or invalid, the role is not `dure_app`, the role check fails with an
  error that starting again cannot fix (SQLSTATE class 42, such as a missing privilege or object, or class 28), or
  the server cannot start, as when `DURE_PORT` is already in use;
- exit status 5 when the database cannot be reached, or the role check cannot run for another reason. Every failure
  while connecting ends here too, because the driver reports no SQLSTATE for it: a login the server refuses (a wrong
  password, an unknown role or database), a host name that does not resolve, or a connection option with a value
  libpq does not accept, such as `sslmode`.

The `dure` operator commands use the same numbers for the same failures; `dure --help` lists the others they can
end with.

Ctrl-C (SIGINT) stops it with exit status 0, after it has closed its database connections.

**Database connections.** The engine holds one connection pool, for the token check and everything else, of up to
`max_size` connections (10 by default); the server's `max_connections` needs room for it. The startup role check
opens one connection of its own before the pool and closes it again.

**A cancelled statement on the database server.** When a request is cancelled (the time limit, a client that went
away) during a database statement, the engine closes that connection, and the server ends the statement within about
a second through `client_connection_check_interval`, releasing its locks. A server that cannot tell that a client has
gone, such as PostgreSQL on Windows, refuses that setting. The engine then logs one warning at startup and serves
without it, and such a statement runs on until `lock_timeout` (5 s) or `statement_timeout` (30 s) ends it, holding
its locks and a connection until then.

It reads the bind address from no setting, so a deployment cannot open it to the network by mistake.

It runs a single process on purpose, with no worker option. The per-key concurrency limit is kept in process memory, so
a second process would double it, and each process would open its own database pool. Restarting it is the host's job, for example with systemd. Exit status 2 means a setting or the database
role is wrong, or the port is taken, which a restart cannot fix: the unit does not restart on it, and an operator has
to look at the journal. Exit status 5 is a database that is not reachable yet, as after a reboot where Postgres starts later than
the engine, or during a short outage: the unit restarts on it, every 5 seconds. A wrong password, database name or
connection option in `DURE_DB_URL` also ends in exit status 5, because the engine cannot tell it apart from a server
that is still starting. If the unit keeps restarting, read the journal (`journalctl -u dure-mem`) for the reason.

```ini
# /etc/systemd/system/dure-mem.service
[Unit]
Description=dure memory engine
After=network-online.target

[Service]
User=dure
EnvironmentFile=/etc/dure-mem/env
ExecStart=/opt/dure-mem/.venv/bin/dure-serve
Restart=on-failure
RestartSec=5
# Exit 2 is a setting or role error, which a restart cannot fix. Exit 5, a database not reachable yet, restarts.
RestartPreventExitStatus=2
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes

[Install]
WantedBy=multi-user.target
```

`/etc/dure-mem/env` holds `DURE_DB_URL`, with the `dure_app` password, and the settings above. systemd reads it as
root before starting the service, so make it owned by root and readable by root only (`chown root:root`,
`chmod 600`); the service user does not need to read it. Keep it out of version control. It must not hold `DURE_MIGRATOR_DB_URL`:
the serving process never needs the migration role. In a container, a restart policy such as `restart:
unless-stopped` does the same job.

`dure-serve` does not write an access log; the proxy keeps one. It does not trust `X-Forwarded-*` headers either:
identity comes from the token, and the proxy does not send them.

## The LLM cost cap

`DURE_LLM_BUDGET_USD` caps what model calls, embeddings included, may cost in one **UTC day**. It stops a runaway
caller; it is not billing. The cost is the engine's own estimate from its price table. Unset, there is no cap, and the
engine logs a warning when it sets up its model client.

- **What counts.** The cost of every call made that day, and an estimate for each call still in flight. A call whose
  estimate would pass the cap is not sent. A call that costs more than its estimate can end above the cap; the next one
  is refused. A call that ends after midnight counts on the day it was sent.
- **It is kept in the database**, in `llm_budget_spent` and `llm_budget_holds`, so a restart does not reset it, and all
  processes that use one API key on one database share one cap. Give them the same value: each compares the shared
  count with its own. The key itself is not stored, only its SHA-256, so a new API key starts the day from zero.
  `sql/004_llm_budget.sql` creates the tables: apply it before the new version of the engine starts, because without
  them every model call is refused.
- **When it is reached**, model calls start again at 00:00 UTC. To go on sooner, raise `DURE_LLM_BUDGET_USD` and restart
  the engine. A text that `memory_record` queued meanwhile is retried after 1 minute, 10 minutes and 1 hour; when
  the cap is still reached at the last of these, it waits for an admin, who retries it with the `memory_admin` tool.
- **When the database cannot be reached, no model call is sent**, with or without a cap: a call that cannot be counted
  could pass it, and without the database its answer could not be stored either. `memory_recall` then answers a
  retryable `EMBEDDING_UNAVAILABLE`, `memory_record` queues its text for judging if the database is back by then, and the
  engine logs `LLM call not sent: the budget could not be read`.
- **When the database fails while a call is in flight**, the call's answer is kept and its cost may be missing from the
  day's count. The engine logs the amount. That is at most the calls in flight at that moment.
- **After a crash**, the estimates of the calls that were in flight keep counting for 15 minutes, then no longer.

To see the last days' cost, as the migration role:

```sql
SELECT utc_day, spent_usd FROM llm_budget_spent ORDER BY utc_day DESC LIMIT 7;
```

## The proxy

[`deploy/nginx/dure-mem.conf`](../../deploy/nginx/dure-mem.conf) is a template for nginx. nginx was chosen over other
proxies because it can forward a fixed allowlist of request headers (`proxy_pass_request_headers off` plus one
`proxy_set_header` per header); other proxies remove headers by name, and a header nobody thought of passes through.

The template needs nginx 1.25.1 or later, for `http2 on;`. A distribution's own package may be older: Ubuntu 24.04
ships 1.24.0, on which `nginx -t` fails at that line. In that case install nginx from nginx.org's packages
([installation instructions](https://nginx.org/en/linux_packages.html)).

1. Install the file in `/etc/nginx/conf.d/` and **remove the distribution's default site**
   (`/etc/nginx/conf.d/default.conf`, or `/etc/nginx/sites-enabled/default` on Debian and Ubuntu). The template is
   the default server on ports 80 and 443: plain HTTP gets no answer under any name, TLS under any name but the
   engine's, or by IP address, is refused in the handshake, and a request that names the engine in the handshake
   but another host in its `Host` header gets no answer over HTTP/1.1 (444) and 421 Misdirected Request over
   HTTP/2. Neither logs its query string. A default site left in place would still answer its own
   name over plain HTTP and log whole request lines.
2. Replace `mem.example.com` and the certificate paths. Get the certificate the way the host gets others, for example
   with certbot using the DNS or TLS-ALPN challenge: the template does not serve port 80, so the HTTP challenge does
   not work with it.
3. Keep `client_max_body_size` equal to `DURE_MAX_REQUEST_BODY_BYTES` and `proxy_read_timeout` above
   `DURE_REQUEST_TIME_LIMIT_S`.
4. Check the syntax: `deploy/nginx/check.sh` runs `nginx -t` on the template in a container laid out this way, with
   a throwaway certificate. On the host itself, run `nginx -t` after installing the file.
5. Open only 443 (and 80, which the template refuses) in the host firewall. Port 8000 stays closed: it listens on
   loopback anyway.

**Flood limits.** Every request to `/mcp` takes one of the engine's database connections for its token check,
forged tokens included, and a tool call refused for its scope or role writes an audit row. A flood from one address
could fill the pool, after which valid callers get 503 until it drains, and could fill the audit log. The template
limits each client to 20 requests a second (bursts of 40) and 20 open connections on `/mcp`, and 2 a second on
`/healthz`; above that nginx answers 429. A client is an IPv4 address, or an IPv6 /64 prefix, since one IPv6 host
usually holds a whole /64. A small team's agents stay well below these. Clients behind one NAT address share the
limits, so raise them if the whole team comes through one address.

**Concurrent requests.** Every request runs on one event loop, so in the engine nothing but
`DURE_MAX_CONCURRENT_REQUESTS` limits how many are admitted: a request waiting for a database connection or for a
model call's slot holds its place, its body and its task while it waits. A request over the cap is refused before its
token check, so it costs no database work, and it does not wait for a place: the client sends it again after
`Retry-After`. The cap does not tell a search from a model call, and a search is a model call too: `memory_recall`
embeds its query first, so it waits for a model slot like `memory_record` before it reads anything. When the cap is
full a search is refused like any request. The cap protects the engine, not each client's share of it:

- **Without a valid token, a client cannot hold places.** The bearer check reads only the headers, so a request
  without a valid token is answered 401 before its body arrives, and gives its place back at once.
- **A token holder can.** Its request passes the bearer check and keeps its place while its body arrives. So a token
  holder sending bodies slowly, or many requests at once, could keep the others out until the time limit cuts its
  requests.
- **The proxy prevents it.** The template leaves `proxy_request_buffering` at nginx's default (on), so nginx reads each
  body whole, within `client_body_timeout`, before passing the request on; a slow body never reaches the engine. The
  per-client limits above (20 open connections, 20 requests a second) bound how many places one client can take.
- **For a token holder that misbehaves, revoke the token** (`dure token revoke`); its next request is refused at the
  bearer check.

**MCP protocol versions.** The engine serves the protocol versions reached through the `initialize` handshake,
up to 2025-11-25. Protocol 2026-07-28 is not served yet: the MCP SDK sends it down a second request path, which
needs headers the template does not forward. The template answers 400 to a request whose `Mcp-Protocol-Version` is
any other value. The engine answers `GET /mcp`
with 405: it is stateless and opens no event stream, and clients treat 405 as "no stream" rather than reopening it.

**Idle connections.** nginx keeps connections to the engine open between requests. Its `keepalive_timeout` in the
upstream block (4 s) must stay below uvicorn's idle timeout (5 s); otherwise nginx can send a request on a
connection the engine is just closing, and the client gets an occasional 502.

## Check after each change

Run these from a machine outside the host. Read the token into a shell variable without echoing it, and pass it
to commands only through standard input, never as an argument: arguments are visible to every user of the machine
in `ps`.

```sh
read -rs TOKEN    # paste the token, then Enter; nothing is shown
```

| Check | Command | Expected |
|---|---|---|
| HTTPS works | `curl -s https://mem.example.com/healthz` | `{"status":"ok"}` |
| HSTS is sent | `curl -sI https://mem.example.com/healthz \| grep -i strict-transport-security` | one line |
| Plain HTTP is refused | `curl -s http://mem.example.com/mcp` | empty reply (curl exit status 52), no redirect |
| Other names are refused | `curl -sk https://<host IP address>/healthz` | TLS handshake failure (curl exit status 35) |
| The engine is not reachable directly | `curl -s --max-time 5 http://mem.example.com:8000/healthz` | connection refused or timed out |
| A token is needed | `curl -s -o /dev/null -w '%{http_code}' -X POST https://mem.example.com/mcp` | `401` |
| The token works through the proxy | `mcp_initialize` below | `200`, not `421` |
| A foreign origin is refused | `mcp_initialize -H 'Origin: https://evil.example'` | `403` |
| A query string is refused | `curl -s -o /dev/null -w '%{http_code}' 'https://mem.example.com/healthz?x=1'` | `400` |
| Other paths are closed | `curl -s -o /dev/null -w '%{http_code}' https://mem.example.com/docs` | `404` |
| No token in the logs | on the host, see below | `0` |

`mcp_initialize` sends an MCP `initialize` request. curl reads the `Authorization` header from standard input
(`-H @-`), so the token is not in its arguments:

```sh
mcp_initialize() {
  printf 'Authorization: Bearer %s\n' "$TOKEN" | curl -s -o /dev/null -w '%{http_code}\n' https://mem.example.com/mcp \
    -H @- -H 'Accept: application/json, text/event-stream' -H 'Content-Type: application/json' "$@" \
    -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"check","version":"1"}}}'
}
mcp_initialize
```

On the host, count the token in the logs the same way, giving grep the token as a pattern file on standard input
(`-f -`) rather than as an argument:

```sh
printf '%s\n' "$TOKEN" | grep -cFf - /var/log/nginx/dure-mem.access.log /var/log/nginx/dure-mem.error.log
journalctl -u dure-mem | grep -cFf <(printf '%s\n' "$TOKEN")
```

`printf` is a shell builtin, so it does not appear in `ps` either. When done, `unset TOKEN`.

## Logs

- **nginx access log**: the `dure_mem` format writes the method, the path without its query string, the status and
  the timing. No header value.
- **nginx error log**: at `warn`, never `debug`; the debug log writes every request header. Some errors write the
  whole request line, query string included, for example when the engine is down or a body is too large. The
  template refuses a request with a query string on every path at the server level, before the body size check and
  before any location, so no error line holds one. The path itself is still logged, in both logs. The engine never
  reads a token from the URL; tell clients to send it only in the `Authorization` header.
- **The engine**: `dure-serve` logs to standard error, which systemd keeps in the journal. Authentication failures go
  to the `dure_mem.security` log with a reason code and a token id, never the token. A record that waits for an admin
  goes to the `dure_mem.admin` log at `WARNING`, at most once, with the org, the record id, why it waits and how often
  it was retried, never the text. That line is the only notice an admin gets, so send this log to whoever administers
  the org; they review the record with the `memory_admin` tool. The engine does not write an access log of its own; the
  proxy keeps one.

## Issuing and handing over tokens

One token per person, issued by an operator with the `dure` operator commands. These connect with
`DURE_MIGRATOR_DB_URL`, the migration role, which the serving engine never has.

1. **Register the person** if they are not yet: `dure principal add --org <org> ...` (see
   `dure principal add --help`).
2. **Issue the token**: `dure token issue --org <org> --principal <id> --kind human` (or `--kind agent` for an agent
   the person runs). The default scopes are the person's role cap without `memory:write:org`; pass `--scope` for
   fewer. The command prints the token once. The engine stores only its digest, so it cannot be shown again.
3. **Hand it over through the team's password manager.** Create an item that holds only the token, share it with
   that person alone, and delete the item once they confirm in step 5 that the token works. If the team has no
   password manager, use an end-to-end encrypted message that expires on its own, sent to that person only. Never
   use chat channels, email, tickets, wikis or shared documents: they keep copies that others can read. Before
   sharing, confirm through a second channel (in person, or a call) that the account you share with is that
   person's.
4. **Leave no copy behind.** Clear the terminal scrollback, and do not paste the token into a file, a note or a
   command line. If the terminal session is recorded (`script`, tmux logging), turn that off before issuing.
5. **The recipient** puts it into their MCP client's configuration or their system keychain, not into a repository,
   and runs the `initialize` check above once. If it fails, the operator revokes the token and issues a new one rather
   than sending the same one again.
6. **Revoke** with `dure token revoke --org <org> --token-id <id>` (`dure token list` shows the ids) when a token
   may have leaked, when a device holding it is lost, and when the person leaves the team. Revocation takes effect from
   the next request.
7. **A role change** with `dure principal set-role` narrows the person's existing tokens from the next request: a
   token keeps only the scopes the new role allows. The command lists the tokens that carry more, so they can be
   revoked and replaced with ones that match the new role.

Tokens issued this way do not expire, and there is no scheduled rotation. Replacing a token means issuing a new one
and revoking the old one, as in step 6. An expiry and rotation policy is still to be decided before a real team
deployment.
