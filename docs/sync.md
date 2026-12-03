# Sync: push / pull

> Reference page moved out of the README; the README keeps the
> quickstart and the everyday commands.

```bash
rcc push                             # whole project → remote
rcc push jobs/sweep                  # just a subpath (bypasses rccignore)
rcc pull                             # whole remote → project
rcc pull jobs/sweep/                 # fetch a subtree even if it's in rccignore
rcc pull jobs/sweep/ ./out/          # ...reconstructed under ./out/
rcc push --no-ignore                 # bypass rccignore for a whole-project transfer
rcc push --include '*.bin'           # extra include globs
rcc push --no-ignore --filter-file ctx.rules   # rsync merge rules: an allowlist
```

`--filter-file` (repeatable) reads rsync filter rules in merge syntax —
`+ pattern` include, `- pattern` exclude, `P pattern` protect — and applies them
before `rccignore`, so a build-context allowlist such as
`+ /src/***/`, `- /src/*/tests/`, `+ /meta/docker/***`, `+ /pyproject.toml`,
`- *` works when paired with `--no-ignore`. The rules need rsync on PATH.

### Output: quiet by default (issue #6)

`push`/`pull` no longer dump rsync's progress bar and stats block at you. A
real transfer prints a single summary line:

```
$ rcc push
Pushed 42 files (12.34MB sent) → alpha:/srv/app/
$ rcc pull
Pulled 1 file (35B received) → alpha:/srv/app/
```

Pass `-v`/`--verbose` (a root flag, before the subcommand) to see everything
rsync prints — the live progress bar, per-file list, and full stats:

```
$ rcc -v push
sending incremental file list
...
```

`--dry-run` output is unaffected (it was already concise). On failure the rsync
stderr tail is surfaced so you don't need `--verbose` just to see *why*.

### Deletion safety

The default is **non-destructive**. There are two distinct deletion modes:

- `--delete` — bounded sync: deletes remote/local files *inside the non-ignored
  transfer scope* that have vanished from the source. Excluded files are spared.
- `--mirror` — **dangerous** full mirror: also removes rccignore-excluded files
  (`--delete-excluded`). Use this only when you truly want local→remote mirroring.

`--keep-remote GLOB` (repeatable) and the profile-level `keep_remote = [...]`
list protect job-owned paths — `logs/`, `cache/`, `*.safetensors`,
`last_service.env` — from **both** modes. The guard rail lives in the tool, not
your memory.

```bash
rcc push --delete                     # safe bounded sync
rcc push --mirror --keep-remote 'logs/'   # full mirror, but never touch logs/
```

### Clear dry-runs

`--dry-run` no longer buries deletions in a wall of `f.f.....` lines. Deletions
get their own section so a destructive transfer can't hide:

```
$ rcc pull --delete --dry-run
Dry run for /srv/app/
Would DELETE:
  - jobs/old.txt
  - cache/v3/
Would RECEIVE (download):
  + jobs/new.txt
```

