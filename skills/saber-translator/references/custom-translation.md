# Configure a custom translation model

Use the exact provider ID from Saber's settings. This example uses `custom` for an OpenAI-compatible endpoint. On a public server, configure keys in the web settings. A settings transaction cannot store them. If the desired card already exists, reuse its ID and skip creation and credential edits.

For a model that accepts both text and images, use `operation: "vision"` (文本-视觉) for the card and its connection test. The same card can be selected for ordinary translation, high-quality translation, and AI proofreading.

- To list models, call `saber --json ops call fetchModelCatalog --input -` with `provider: "custom"`, `domain: "translation"`, `baseUrl`, and `secret: {"api_key": "…"}` in the JSON sent to stdin.
- To test a selected model, call `saber --json ops call runConnectionTest --params '{"kind":"online_model"}' --input -` with `provider`, the same `operation` as the card, `baseUrl`, `secret`, and the selected `model`. Check `data.success` before submitting translation.

For a new local card, read `saber --json settings get` and build a single transaction for `saber --json settings apply --input -`.

| Entry | Fields to set |
| --- | --- |
| `settings` row `online_models` | Append to `payload.models` a card with `id` (a new UUID), `modelName`, `operation: "text"`, `extraBody: {}`, and `connection: {"id":"<connection UUID>","provider":"custom","baseUrl":"<endpoint>"}`. Copy the full `connection` object into `payload.providerDefaults.custom` and keep the other defaults. |
| `settings` row `translation` | Preserve the existing payload and set `payload.translation.onlineModelId` to the card UUID. Remove `provider` from the same selection if switching from a local provider. |
| `credentialEdits` | Add `{"domain":"online_model_connection","provider":"<connection UUID>","baseRevision":0,"clientRef":"new-card-key","secret":{"api_key":"…"}}`. |
| Optional `providerSettings` row for domain `translation` | To set translation options, use the card UUID as `provider` and send the feature options in `payload`. Omit the model name, address and credential from the row. |

Use the current revision as `baseRevision` on existing rows and zero for a new provider row or credential. Reread settings and check the binding and `hasKey` after saving. The CLI omits `secret` from settings results. Keep credentials in the private stdin stream or fill them using the web settings.

## High-quality translation and AI proofreading

Use a card with `operation: "vision"`. Save its binding with the same settings transaction.

- For high-quality translation, set `hqTranslation.onlineModelId` in the translation settings payload. Submit `jobs submit translate` with `{"config":{"mode":"hq"}}`.
- For AI proofreading, enable `proofreading.enabled` in the translation settings payload. Reuse a saved round or copy the `hqTranslation` settings into a new round in `proofreading.rounds` with a new UUID `id` and a `name`. Set its `onlineModelId` to the card UUID. Submit the same command with `{"config":{"mode":"proofread"}}` for pages with saved translations.

## Direct image translation

Bind an `imageToImage` card to `imageTranslation.onlineModelId` in the translation settings payload. Set `imageTranslation.prompt` to specify the language and lettering instructions, or leave it empty to use the default prompt for the effective target language. Request settings in that section are `rpmLimit`, `timeoutSeconds`, `businessRetries` and `transportRetries`.

Run `jobs submit translate <chapter-id> --input request.json` with `{"config":{"mode":"image"}}` and optional `pageIds` in the file. Saber sends the original pages to the model and saves the returned page images as translation results.
