---
name: saber-translator
description: Use the Saber-Translator CLI to import manga, configure its models, translate and proofread chapters, edit bubbles, analyze manga, and export the resulting images or documents.
---

# Operate Saber-Translator

Run `saber --json status` to identify the server profile and installed models. Use `python -m saber_cli` from a source checkout or `saber.exe` from the Windows package. Start either local installation with `saber serve` if the server is stopped. Add `--server <origin>` before a client command to target a different instance.

For Docker, start with `docker compose up -d --wait` and run commands with `docker compose exec -T saber saber`. CLI file arguments then refer to paths inside the container. Use `docker compose cp ./manga saber:/tmp/saber-input` before importing `/tmp/saber-input`, and `docker compose cp saber:/tmp/export.zip ./export.zip` after exporting to `/tmp/export.zip`. Reuse the same Compose project and files as startup, including the GPU override when applicable. A host-side Saber CLI can also upload or download files directly.

## Configure a workflow

- Use `saber --json models list` to find local model IDs and installation status. `saber --json models install <id> ...` starts the normal downloader. Poll `data.task` with `models list` and check that the target `data.models` entries report `installed=true`. For Manga OCR and LaMa Manga with the default detection refinement and automatic text color, install `detector_default saber_yolo manga_ocr ocr_48px lama_manga`. Keep `detector_default` for mask detection when using another text detector, and adjust the OCR and repair weights to match the saved settings.
- Read `saber --json settings get` for card IDs, bindings and revisions. Local credential summaries expose `hasKey` and version metadata. Secret values stay out of CLI results and downloads. Reuse an existing card by ID. For a new local card, follow the [custom translation setup](references/custom-translation.md) and keep the secret in the web form or private stdin. Public deployments use temporary browser leases. If a lease expires, ask the user to reload Saber in the browser that holds the key.
- Sign in to an account-based service with `saber auth login <username>` using its HTTPS address. The CLI keeps a separate session for each origin. Use the server's reported capabilities and permissions to choose operations.

## Translate, edit and export

1. Find the target book and chapter with `saber --json books list` and `saber --json chapters list <book-id>`. Create them when needed using `books create --input <json>` and `chapters create <book-id> --input <json>` with a `title` field.
2. Run `saber --json chapters import <chapter-id> <folder-or-archive>` and wait for the returned `jobIds`. Folder contents are uploaded with relative names and ordered by the server. The import freezes the saved text style unless an explicit `--style` file is supplied.
3. Run `saber --json jobs submit translate <chapter-id>` and `saber --json jobs wait <job-id>`. Use `--input <json>` for workflow options such as `{"config":{"mode":"hq","executionMode":"sequential"}}`. Read failed items with `jobs status <job-id>` and submit `jobs retry-failed <job-id>` when the user wants those items retried. A stopped wait leaves the task available by ID.
4. Read `chapters pages <chapter-id>` and `pages get <page-id>`. For proofreading, line breaks or style changes, build a patch from `ops describe updatePageDocument` and save it with `pages edit <page-id> --input <json>`. When the new text needs to fit a fixed box, call `calculatePageTextFit` with the saved revision and relevant bubble IDs, then apply the suggested `fontSize` with `pages edit`. On a revision conflict, reread the document before applying the intended changes. Check `getPageRenderStatus` for the new render. To download an image, pass the UUID at the end of its asset URL (for example `sourceUrl` on a page) to `export asset <asset-id> --output <path>`.
5. Create a ZIP with `export chapter <chapter-id> --input <json>` using `{"format":"zip","imageFormat":"png","preserveOriginalFilenames":true}` for PNG output. Wait for the job and download its artifact with `export asset <asset-id> --output <path>`. Use `export text <chapter-id> --output <path>` for Saber JSON and `pages psd <page-id> --output <path>` for editable PSD.

## Discover another operation

Use `saber --json ops list`, optionally with `--tag`, to find manga analysis, individual page or bubble operations, style tools, and the other operations mounted by this deployment. `ops describe <operationId>` shows the current contract. Invoke it with `ops call <operationId> --params '{"page_id":"…"}' --input <json>`. Pass documented headers such as a Studio revision with `--headers '{"If-Match":7}'`. For multipart uploads add `--file FIELD=PATH`. Binary results need `--output`. With `--json`, stdout contains the result or error envelope and stderr carries progress. For write retries, reuse the same supported `--idempotency-key` and unchanged input.

For `askInsightQuestion` and `streamStudioAgent`, check the exit code and the final JSON envelope. A partial answer on stderr can precede an error. A missing `done` event means the answer is incomplete. With `--output`, Saber saves the event stream only after success. Job and operation event subscriptions can end without a `done` event.
