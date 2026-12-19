# Contributing

한국어: [CONTRIBUTING.ko.md](CONTRIBUTING.ko.md). This English file is the source of truth; a PR that changes one changes the other.

## Workflow

1. **Start from an issue.** Pick one or open one with the bug, feature or task form. A follow-up that comes out of a review is a task.
2. **Branch from `main`.** Name the branch `type/short-name`, for example `feat/evidence-engine`.
   If your branch is stacked on another branch that is not merged yet, move it after that one is squash-merged: `git rebase --onto origin/main <base-branch> <your-branch>`. The squash commit on `main` replaces the base branch's commits, so changing the PR base alone leaves them in your PR.
3. **Open a pull request** and fill in the template. Link the issue with `Fixes #123`, or `Part of #123` when the PR does not finish it.
4. **Merge by squash** once CI passes and a reviewer approves. The branch is deleted automatically.

## Issue priority

Issues have a **Priority** field: Urgent, High, Medium or Low. It says how important an issue is, not when it can start. What an issue waits for goes in the issue body, and how big it is goes in the Size or Effort field.

- **Urgent**: something is wrong now on `main` or for the people using it: CI on `main` is red, there is a security problem (a leaked secret, an access check that lets the wrong caller in), or data is lost or exposed. Drop other work and fix it before the next merge.
- **High**: a caller can get a wrong or inconsistent answer; an access or security rule has more than one owner; a rule is copied in places that must not drift, and a wrong copy would change behavior; or the issue blocks the next one on the critical path. Pick it up as soon as what it waits for has landed.
- **Medium**: nothing is wrong for callers today, but leaving it costs more later: it is cheapest to do now, copies have already drifted in tests or docs, or operators can be misled. Schedule it with related work.
- **Low**: readability, or duplication with no risk of drift today. Do it when you are already changing that code.

Whoever opens an issue proposes a level with a one-line reason, in the Priority section of the issue form or in a comment. A maintainer sets the field when triaging. Only organization members can see the field, so the reason in the issue is what other contributors see. An issue that nobody has assessed has no priority until triage; there is no default level.

When the situation changes, for example a blocker lands or a bug turns out to reach callers, change the field and say why in a comment.

## Sub-issues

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

Follow the code conventions in [CONVENTIONS.md](CONVENTIONS.md). Reviews refer to them.

## Use of AI

AI tools are welcome here, including agents that open issues and pull requests and write their descriptions.

- **You are responsible for what you submit.** Read the whole diff before you ask for review, be able to explain every change in it, and answer review comments yourself.
- **Disclose it in the PR.** Check "AI assistance was used to create this PR" in the template and name the tool. Because the PR description becomes the commit body, this is also the record in git history.
- **Do not credit a model in commits.** No `Co-Authored-By` or similar trailer for an AI tool. The repository's `.claude/settings.json` turns this off for Claude Code; if you use another tool, turn it off there.

Instructions for coding agents are in [AGENTS.md](AGENTS.md).
