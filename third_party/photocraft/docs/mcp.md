# MCP conventions

## Set up

Agents use PhotoCraft through its own CLI alone: `photocraft-cli mcp` is an MCP server on stdio.

1. Install `photocraft-cli` onto `PATH` with `cargo install --path apps/photocraft-cli --locked`
   ([details below](#install-and-register)), or use the one a release ships
   ([installed releases](../book/src/automation/mcp.md#from-an-installed-release)). A
   `cargo build --release -p photocraft-cli` leaves the binary in `target/release`, not on `PATH`.
2. Register it with your agent tool as a stdio MCP server, with absolute folders (replace
   `/work/project` with an existing folder). You don't run this command in a terminal: the agent
   tool starts it and talks to it over stdin and stdout. If `photocraft-cli` is not on the
   tool's `PATH`, put the binary's absolute path in `command`.

```json
{"mcpServers":{"photocraft":{"command":"photocraft-cli","args":["mcp","--headless","--automation-read-root","/work/project","--automation-write-root","/work/project"]}}}
```

3. Restart the agent tool so it starts the server.

With `--headless`, as above, the agent can open files only below the read root and save only
below the write root; leaving a root out denies that direction of file access. See [Start a session](#start-a-session) for more
read roots and what a write root allows. `--headless` runs an in-process engine session without
a window; without it, a build with the suite's experimental `AI-MCP` flag may reach the open
PhotoCraft window instead. To drive a running PhotoCraft from scripts or tests, start it with
`photocraft --control <port>` and use `photocraft-cli mcp --bridge` (below).

## Install and register

From the repository root, with the [source-build prerequisites](development.md#prerequisites)
installed, install the CLI independently of the build directory:

```sh
cargo install --path apps/photocraft-cli --locked
# POSIX shells, for Cargo's default install location:
export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
photocraft-cli --help
photocraft-cli mcp --help
```

Cargo installs a binary, not a symlink into `target/`, so it survives `cargo clean`.
Re-run the install command after updating the checkout.
By default the executable goes in `$CARGO_HOME/bin` (`~/.cargo/bin` when unset), or
`%USERPROFILE%\.cargo\bin` on Windows. If you set `--root`, `CARGO_INSTALL_ROOT`, or
Cargo's `install.root`, use that installation root's `bin` directory instead. Add it
to the `PATH` inherited by the MCP client, not just an interactive shell, and restart
the client after changing its environment.

Register the installed command with the configuration in [Set up](#set-up); agent tools with
a command line for adding servers take the same command and arguments for the server they start:
`photocraft-cli mcp --headless --automation-read-root /work/project --automation-write-root /work/project`.

Linux `.deb` and `.rpm` packages already install `/usr/bin/photocraft-cli`; those users
can skip the source install. Other release locations are listed in the
[installed-release guide](../book/src/automation/mcp.md#from-an-installed-release).
Installing the CLI does not start or register an MCP server automatically.

If a client reports `ENOENT` or "Executable not found in $PATH", verify the install with
`command -v photocraft-cli` (PowerShell: `Get-Command photocraft-cli`) in the client's
environment. If that environment cannot be changed, set JSON `command` to the absolute
installed binary path, not a literal `~` or `$HOME` expression. Avoid symlinks into
`target/release`: cleaning the build directory breaks them. A source build alone does
not put the CLI on `PATH`.

## Start a session

PhotoCraft follows the same conventions as FilmCraft #28. Start a headless session:

```sh
photocraft-cli mcp --headless \
  --automation-read-root /work/project \
  --automation-read-root /library/reference \
  --automation-write-root /work/project
```

Repeat `--automation-read-root` to grant ordered read directories in headless `mcp`, `serve`,
or desktop `photocraft --control`. Both `--flag <dir>` and `--flag=<dir>` work and can be mixed;
duplicate read roots are allowed. Relative file requests search the roots in launch order.
Headless reads select the first existing regular file; only a missing file tries the next root.
Directory, permission, path-escape and decoding errors stop headless requests instead of falling back.
Desktop `app.open`, including bridged `doc_open`, also supports native directory `.pcraft`
documents through the selected read capability. An earlier root's ZIP file wins over a later
root's directory; loading errors in a selected directory are terminal. Directory opens have
no implicit save target, even through the write root's capability, and need explicit layered
Save As beneath the write root.
All configured roots must be valid existing directories; an empty, missing or invalid root
fails startup rather than being dropped.

There is still only one `--automation-write-root`. Repeating it is a usage error (exit 2),
even with an identical value or mixed flag syntax. Writes are relative to that root, with no
fallback to any read root. Read and write authority are independent; a write root does not grant
reads, and omitting either kind of root denies that direction of filesystem access.
Absolute request paths must be beneath a corresponding granted root and are opened through
its directory capability, without ambient filesystem resolution of the requested path.

A document opened through a read root that does not share the write root's held directory
capability has no implicit save target. The same configured root shares that capability;
canonical filesystem identity is not inferred. Use an explicit `doc_save {path:"copy.pcraft"}`
(or another supported layered format) beneath the write root to establish one. Aliases and nested roots conservatively also
require explicit Save As; a flat export does not establish a save target. Existing restrictions
on pathless saves still apply. These grants do not enable ambient asset reads or headless
directory-bundle access; desktop directory `.pcraft` reads remain scoped to the granted capabilities.

Bridge mode uses `--bridge` and `--control-token-file` as described in
[development.md](development.md). Configure all roots on the desktop process; passing root flags
to `photocraft-cli mcp --bridge` is a usage error because the bridge cannot grant them.
UI tools require a running desktop app. The desktop environment variable
`PHOTOCRAFT_AUTOMATION_READ_ROOT` supplies one fallback directory only when no explicit read-root
flags are present; explicit flags replace it, preserving CLI order. Similarly, one explicit
write-root flag overrides `PHOTOCRAFT_AUTOMATION_WRITE_ROOT`. These variables do not grant
headless CLI file access.

A client has the full rights of the roots it is given: it can read any file below the read
root, and `doc_save`, `doc_export` and the export tools can create files anywhere below the
write root. `doc_save` and `doc_export` replace an existing file only when its extension is an
image or document format PhotoCraft writes (PNG, JPEG, TIFF, PSD, PSB, .pcraft, OpenRaster,
PDF, …) or its bytes are an image; anything else (`src/main.rs`, `.env`) is refused and left
untouched. The multi-file exports (layers, data sets) never replace a file. An agent reads
text from documents (layer names, metadata) that may try to steer it, so prefer a dedicated
output folder as the write root over a whole project.

Use absolute root paths in MCP client configurations, since a relative root is resolved from
the client's launch directory. In bridge mode, configure roots on the **desktop app**; root
flags on `photocraft-cli mcp --bridge` are rejected. Explicit `--control-token` and
`--control-token-file` flags require `--bridge` (or `PHOTOCRAFT_CONTROL_PORT`) and are mutually
exclusive. Bridge credentials can also come from `PHOTOCRAFT_CONTROL_TOKEN` or `PHOTOCRAFT_CONTROL_TOKEN_FILE`.

MCP and `serve` switches such as `--headless`, `--gpu`, `--no-gpu` and `--help`/`-h` take no
value. Value options take one non-empty value each; `--automation-read-root` may repeat to
add ordered read directories, while other launch options cannot be repeated. Missing values, stray positional arguments and options for the wrong mode are
usage errors (exit 2), reported on stderr before the server starts; stdout stays available for
protocol messages. For `serve`, explicit credential flags require `--port` (or
`PHOTOCRAFT_CONTROL_PORT`); stdio needs no control token.

## Tools and resources

- `command_list`: start with `{"compact": true}` for `{id, label, enabled}` rows, then
  request `{"id": "layer.new.layer"}` for one full row with its parameter docs and disabled
  reason. Every mode returns a bare JSON array. An exact id with no match returns `[]`.
  The default still returns `{id, label, menu, shortcut, params, enabled, disabledReason,
  needsDocument}` rows. `filter` and `enabled_only` work with either row format (see
  [Command list replies](control-protocol.md#command-list-replies)).
- `command_run`: `id`, optional `params` and `wait`. Command parameters remain engine-defined.
- `command_batch`: ordered `steps`, optional `stop_on_error` (default true); stops at the first
  error unless false. Not an atomic transaction: earlier successful steps stay applied, with
  no rollback. Existing per-step results and reply budgets are preserved.
- `doc_inspect`: layer tree, history and selection; an empty session returns `document:null`.
  Every layer (including groups and nested children) reports raster-only `hasMask`,
  `hasVectorMask` for vector mask presence, and `vectorMaskEnabled` (`true`/`false` when
  present, `null` when absent). A disabled vector mask still has `hasVectorMask:true`.
- `render_preview`: bounded PNG content; `index` and `max_side` (default 1024, maximum 2048).
- `ui_inspect` and `ui_screenshot`: live app state/window in bridge mode.

`render_preview` is the only preview tool listed. Existing clients can still call the
`doc_render_preview` alias. Every listed tool has a title
and all four annotation hints. Reads (`command_list`, `doc_inspect`, `session_list`, the
previews, `ui_inspect`, `ui_screenshot`, `jobs_list`) are read-only and idempotent. `doc_new`,
`doc_open`, `doc_place`, `doc_select` and the scoped exports (`doc_export_layers`,
`doc_export_data_sets`, which refuse to overwrite) are not destructive; `doc_select` is also
idempotent. Generic command/control tools conservatively advertise writes; file saves may
replace existing image and document files. Hints do not grant permission.

After a failed batch, `completed` and per-step `results` report successful steps, not a
rolled-back transaction. Inspect the document and its history with `doc_inspect`; commands
do not necessarily add one history entry each. For undoable edits, use `command_run` with
`{"id":"edit.undo","params":{}}` once per undoable history entry added, inspecting history
as you recover. Undo does not roll back files written to disk. If a reply-budget error says
the current step may have completed, inspect its effects before retrying or undoing it.

Before experiments, use `command_run` with `image.duplicate` and `{}` params, or
`history.newDocument` and `{}` params (copies the current state by default). Both create a
new active document, leaving the source unchanged; run experimental edits on that copy.
The optional `state` parameter of `history.newDocument` selects a retained historical state.

Unknown tool arguments return JSON-RPC `-32602`, naming the key, before execution. Batch
step envelopes are strict too. Nested engine `params` retain their command-specific handling.
Tool execution failures return `isError:true`. A worker panic becomes a tool error and the
existing poisoned-session recovery keeps serving. Invalid JSON lines receive `-32700` with
`id:null`; the next line is still processed.

Embedded Smart Objects support `command_run` with `layer.smartObjects.editContents` and
`layer.smartObjects.convertToLayers`, optionally targeting `params.layer`. Use
`layer.smartObjects.saveContents` in an opened contents document to update its parent in memory;
save nested contents from the inside outward, then `doc_save` the parent to a scoped path.
`doc_save` on a contents document exports that document rather than updating its parent.
No filesystem root is needed for the in-memory commands. External linked sources that require
a file read remain refused. See the [control policy](control-protocol.md#engine-commands)
for the shared restrictions.

`photocraft://document` and `photocraft://commands` return live JSON matching `doc_inspect`
and `command_list`. Resource reads are uncached; tool/resource catalogs are private and cached
for ten minutes. List/read responses include the MCP 2026-07-28 result/cache fields.

## Progress and cancellation

`command_run` (and each `command_batch` step) that waits, the default, runs a job-capable
command (filters, Content-Aware Fill/Scale, Photomerge, …) as a background job and returns its
result when the job ends. Meanwhile the server serves other calls (`doc_inspect`, `jobs_list`,
…), and the running job shows in `jobs_list`. With `_meta.progressToken`, the call sends
`notifications/progress` with the job's progress (0–1, `total` 1; for a batch, finished steps
plus the current step's fraction, `total` the step count) and the job's `message`, increasing
strictly and at most ten per second. `notifications/cancelled`, or the client dropping the
request, cancels the job: the document stays unchanged and a cancelled batch runs no further
step. A job that already finished before the cancellation arrived stays applied. Commands that
are not jobs still run to the end.

Headless, the session runs the job itself (#8129). In bridge mode (#8130) the app runs it: the
server starts it with `engine.execute {wait: false}` (sent once, never resent) and polls
`jobs.list`, so a job may run past the bridge's 55s reply timeout. A command that is not a job,
a UI command id and a lost reply to the start still fail at that timeout; see
[MCP bridge](control-protocol.md#mcp-bridge) for the limits.

A direct headless `command_run` of `file.export.renderVideo` reports frame counts when
`_meta.progressToken` is present (a string or number). Notifications increase strictly,
are throttled to at most ten per second except completion, and include `total`. No token
means no progress notifications. Ping remains responsive while rendering.

```json
{"jsonrpc":"2.0","id":20,"method":"tools/call","params":{"name":"command_run","arguments":{"id":"file.export.renderVideo","params":{"dir":"frames","format":"png"}},"_meta":{"progressToken":"export-20"}}}
{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":20}}
```

Create a document and timeline first (`doc_new`, then `timeline.create`). Export uses the
configured write root and creates `dir` beneath it. Filenames must be single components;
absolute paths, traversal and escaping symlinks are rejected. Existing target filenames
are refused, including symlinks, so a cancelled or failed job cannot replace an earlier export.
Only files actually created by this job are removed on cancellation, error or an escaped panic;
unrelated files and the destination directory remain. PNG sequences and animated GIF share
the engine renderer. The document and playhead are unchanged.

Cancellation suppresses the request response and stops at a frame boundary (the current
frame/encoding may finish first). Unknown request ids are ignored. Render Video stays a
synchronous command even with `wait:false`; other job-capable commands keep their existing
`jobs_list`/`jobs_cancel` behavior. Render Video as a `command_batch` step reports no
progress and cannot be cancelled. Nested engine actions and bridge Render Video remain denied by the existing
ambient-filesystem policy; the new scoped writer is available for direct headless commands.
