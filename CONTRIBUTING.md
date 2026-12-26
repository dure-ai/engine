# Contributing

한국어: [CONTRIBUTING.ko.md](CONTRIBUTING.ko.md). This English file is the source of truth; a PR that changes one changes the other.

## Workflow

1. **Start from an issue.** Pick one or open one with the bug, feature, task or discussion form. A follow-up that comes out of a review is a task.
2. **Branch from `main`.** Name the branch `type/short-name`, for example `feat/evidence-engine`.
   If your branch is stacked on another branch that is not merged yet, move it after that one is squash-merged: `git rebase --onto origin/main <base-branch> <your-branch>`. The squash commit on `main` replaces the base branch's commits, so changing the PR base alone leaves them in your PR.
3. **Open a pull request** and fill in the template. Link the issue with `Fixes #123`, or `Part of #123` when the PR does not finish it. Dependabot's PRs are exempt.
4. **Merge by squash** once CI passes and a reviewer approves. The branch is deleted automatically.

## Issues

Every issue has a type, labels, a priority and an effort, and a design reference when it is based on the design document. Whoever opens an issue proposes them in the issue or in a comment, with a one-line reason for the priority, and a maintainer sets them when triaging. An issue that nobody has assessed stays empty until triage; there are no default levels. When the situation changes, for example a blocker lands or a bug turns out to reach callers, change the field and say why in a comment.

### Type

The kind of issue is its GitHub issue type, not a label or a title prefix. Each issue form sets it.

- **Bug**: the engine or its MCP server errors out or gives a wrong result.
- **Feature**: a new capability, or an improvement that callers can see.
- **Task**: any other work, such as a refactor, tests, docs or CI, or a follow-up from a review.
- **Discussion**: a question for the team to discuss and decide, such as a design choice or a proposal. Close it when the outcome is recorded in a comment and, for a design question, in the design document.

A planned card from the design uses the task form, and a maintainer sets its type to Feature when triaging.

The forms set the type only for issues opened on the web. From the command line, pass it to `gh issue create --type Task` (GitHub CLI 2.94 or later), or set it afterwards with `gh issue edit <number> --type Task`. Through the API, send `type`, as in `gh api repos/dure-ai/engine/issues -f title=... -f body=... -f type=Task`. Only people with push access can set the type; for anyone else GitHub drops it silently, and a maintainer sets it when triaging.

### Labels

Labels say what an issue is about. Give an issue every area label it touches:

- `area: domain`: `domain/` and `ports/`, the models and access rules and the interfaces the layers share.
- `area: store`: `infra/postgres/` and `sql/`, the database code, schema, migrations and roles.
- `area: model calls`: `infra/upstage/`, the LLM and embedding calls, prompts and pricing.
- `area: mcp`: `adapters/mcp/`, the MCP server, its auth and its entry point.
- `area: cli`: the operator CLI in `adapters/cli.py`.
- `area: config`: `config.py` and the settings it reads.
- `area: tests`: test helpers and fixtures. A test that comes with a code change takes that code's area.
- `area: ci`: the workflows, `compose.yaml` and the build setup.
- `area: docs`: the README, the guides in the repository root, and the issue and PR templates.

State labels go on top of the areas. `needs decision` marks a Task, Bug or Feature that cannot start until a question is answered; take it off once it is answered. A question that is itself the work is a Discussion issue instead. `good first issue`, `help wanted`, `duplicate`, `invalid` and `wontfix` mean what they usually mean on GitHub.

### Priority

Priority is how important an issue is: Urgent, High, Medium or Low. It is not about timing: what an issue waits for goes in the issue body.

- **Urgent**: something is wrong now on `main` or for the people using it: CI on `main` is red, there is a security problem (a leaked secret, an access check that lets the wrong caller in), or data is lost or exposed. Drop other work and fix it before the next merge.
- **High**: a caller can get a wrong or inconsistent answer; an access or security rule has more than one owner; a rule is copied in places that must not drift, and a wrong copy would change behavior; or the issue blocks the next one on the critical path. Pick it up as soon as what it waits for has landed.
- **Medium**: nothing is wrong for callers today, but leaving it costs more later: it is cheapest to do now, copies have already drifted in tests or docs, or operators can be misled. Schedule it with related work.
- **Low**: readability, or duplication with no risk of drift today. Do it when you are already changing that code.

### Effort

Effort is how much work an issue is: High, Medium or Low. It says nothing about importance or timing.

- **Low**: one small PR, about a day or less.
- **Medium**: one PR of normal size, up to a few days.
- **High**: more than one PR, or more than a week. Make it a parent issue with sub-issues, and give each sub-issue its own effort.

### Design ref

Design ref is the design document version and section the issue is based on, for example `v1.4 13.2`. Put the card id first when there is one (`E05 · v1.4 15`), and separate several sections with commas. An issue that is not based on the design, such as CI, tooling or a review follow-up with no design section, leaves it empty. Only organization members can see the field, so the issue body still names the design section. When a new design version moves the section, update the field.

### Sub-issues

When one change is too big for one reviewable PR, split it with GitHub sub-issues.

- **Parent issue**: states the whole goal and the "Done when" for the whole. If the split is only to keep each PR small, say so here, so reviewers know the pieces are one change.
- **Sub-issues**: one per PR-sized piece, each with its own "Done when". Add them with GitHub's sub-issue feature, not only a `Part of #123` line, so the parent shows progress.
- **Pull requests** link their sub-issue with `Fixes #123`. No PR closes the parent; close it when its sub-issues are done.
- **Order**: when a piece has to wait for another, say so in its sub-issue and mark it as blocked by that issue.
- **Priority**: each sub-issue gets its own level. The parent takes the highest level among its open sub-issues.

## Pull requests

We squash-merge, so each PR becomes one commit on `main`: the PR title is the commit subject and the PR description is the commit body.

- **Title**: `type(scope): description`, for example `fix(server): reject an empty team`. The scope is optional. CI checks the format.
- **Types**: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `ci`, `build`, `chore`, `revert`.
- **Description**: write it for someone reading `git log` a year from now. Say what changes and why, and how you tested it. Put questions for the reviewer, screenshots and other discussion in PR comments, not in the description.
- **One PR, one change.** Leave unrelated cleanup for another PR.
- Write titles, descriptions and commit messages in English.

## Development

Python 3.14, [uv](https://docs.astral.sh/uv/), and PostgreSQL with the pgvector extension. The repository is a single uv project, `dure-mem`.

Only Python 3.14 is supported. The engine normalizes text with the Unicode data of the running Python before it hashes it, so a stored hash can stop matching under another Python minor.

```bash
uv sync                 # install the development tools
uv run ruff check .     # lint
uv run basedpyright     # type check
```

Run these before you push.

### Database

The supported PostgreSQL versions are 17 and 18, with pgvector 0.8.7. CI runs the tests on both. `compose.yaml` starts 18 by default; set `DURE_PG_TAG=0.8.7-pg17` for 17, and `DURE_PG_PORT` if port 5432 is taken.

```bash
docker compose pull                                # fetch the current image for the tag
docker compose up -d --wait --renew-anon-volumes   # start PostgreSQL on an empty database and wait until it is ready
DURE_TEST_DB_URL=postgresql://dure_migrator:dure_migrator@127.0.0.1:${DURE_PG_PORT:-5432}/dure uv run pytest -n auto
```

Without `DURE_TEST_DB_URL` the database tests are skipped, or fail when `CI` is set.

The tests set the password of `dure_app`, a role of the whole server, to a constant in this repository. So the database tests fail unless the server is on this machine: `DURE_TEST_DB_URL` has to name every host by a loopback address, `localhost` or a socket directory, and each connection the test setup opens has to reach a loopback address or a socket. A URL without a host, or with a `service`, is refused too, since `PGHOST` or a service file would choose the server. Set `DURE_TEST_DB_ALLOW_REMOTE=1` to turn the checks off for a throwaway server you reach by another address, such as a service container; no other value does. That server then has the published password on its `dure_app` role, so set it only for a server you throw away. The checks cannot see through a tunnel or a forwarded port on a loopback address, so do not point one at a server you keep.

Pull the image again after each PostgreSQL minor release. The tag, such as `0.8.7-pg18`, stays the same when the server inside it is updated, and `docker compose up` keeps using the image you pulled before.

The image keeps its data directory in an anonymous volume, and `docker compose up` carries that volume over when it recreates the container, so the old data survives a new image. `--renew-anon-volumes` gives the new container a fresh volume, so every start, including one after a pull or a change of `DURE_PG_TAG`, begins with an empty database. Leave the flag out to keep data across a restart; the tests do not need it, because they create their own databases.

Follow the code conventions in [CONVENTIONS.md](CONVENTIONS.md). Reviews refer to them.

## Use of AI

AI tools are welcome here, including agents that open issues and pull requests and write their descriptions.

- **You are responsible for what you submit.** Read the whole diff before you ask for review, be able to explain every change in it, and answer review comments yourself.
- **Disclose it in the PR.** Check "AI assistance was used to create this PR" in the template and name the tool. Because the PR description becomes the commit body, this is also the record in git history.
- **Do not credit a model in commits.** No `Co-Authored-By` or similar trailer for an AI tool. The repository's `.claude/settings.json` turns this off for Claude Code; if you use another tool, turn it off there.

Instructions for coding agents are in [AGENTS.md](AGENTS.md).
