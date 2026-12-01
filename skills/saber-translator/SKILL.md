---
name: saber-translator
description: Use the Saber-Translator CLI to import manga, configure its models, translate and proofread chapters, edit bubbles, analyze manga, and export the resulting images or documents.
---

# Operate Saber-Translator

Run `saber --json status` to identify the server profile and installed models. Use `python -m saber_cli` from a source checkout or `saber.exe` from the Windows package. Inside the Docker service, use `docker compose exec -T saber saber`. For a folder on the client machine, use the client-side CLI so it can upload that folder. Add `--server <origin>` before the command to target a different instance.

## Configure a workflow

- Use `saber --json models list` to find local model IDs and installation status. `saber --json models install <id>` starts the normal downloader. Poll the catalog task before relying on newly installed weights.
- Read `saber --json settings get`. The `online_models` settings row contains cards and provider defaults. Translation selects its provider in the `translation` settings row and binds the card through `providerSettings` for that provider and domain, using `payload.onlineModelId`. Inspect `saber --json ops describe saveSettingsTransaction` for the write contract and use each current revision when saving.
- For an online model, explain the provider, required capability, model and endpoint. The user can enter their API Key directly in Saber's settings or supply a private input stream to the settings transaction. Run the provider's connection test before submitting a large translation task.
- Sign in to an account-based service with `saber auth login <username>` using its HTTPS address. The CLI keeps a separate session for each origin. Use the server's reported capabilities and permissions to choose operations.

## Translate, edit and export

1. Find the target book and chapter with `saber --json books list` and `saber --json chapters list <book-id>`. Create them when needed using `books create --input <json>` and `chapters create <book-id> --input <json>` with a `title` field.
2. Run `saber --json chapters import <chapter-id> <folder-or-archive>` and wait for the returned `jobIds`. Folder contents are uploaded with relative names and ordered by the server. The import freezes the saved text style unless an explicit `--style` file is supplied.
3. Run `saber --json jobs submit translate <chapter-id>` and `saber --json jobs wait <job-id>`. Use `--input <json>` for workflow options such as `{"config":{"mode":"hq","executionMode":"sequential"}}`. Read failed items with `jobs status <job-id>` and submit `jobs retry-failed <job-id>` when the user wants those items retried. A stopped wait leaves the task available by ID.
4. Read `chapters pages <chapter-id>` and `pages get <page-id>`. For proofreading, line breaks or style changes, build a patch from `ops describe updatePageDocument` and save it with `pages edit <page-id> --input <json>`. On a revision conflict, reread the document before applying the intended changes. Check `getPageRenderStatus` when the user needs the new image.
5. Create a ZIP with `export chapter <chapter-id> --input <json>` using `{"format":"zip","preserveOriginalFilenames":true}`. Wait for the job and pass its artifact `assetId` to `export asset <asset-id> --output <path>`. Use `export text <chapter-id> --output <path>` for Saber JSON and `pages psd <page-id> --output <path>` for editable PSD.

## Discover another operation

Use `saber --json ops list`, optionally with `--tag`, to find manga analysis, individual page or bubble operations, style tools, and the other API operations. `ops describe <operationId>` shows the current contract. Invoke it with `ops call <operationId> --params '{"page_id":"…"}' --input <json>`. Pass documented headers such as a Studio revision with `--headers '{"If-Match":7}'`. For multipart uploads add `--file FIELD=PATH`. Binary results need `--output`. With `--json`, stdout contains the result or error envelope and stderr carries progress. For write retries, reuse the same supported `--idempotency-key` and unchanged input.
