# Configure a custom translation model

Use the exact provider ID from Saber's settings. This example uses `custom` for an OpenAI-compatible endpoint.

- To list models, call `saber --json ops call fetchModelCatalog --input -` with `provider: "custom"`, `domain: "translation"`, `baseUrl`, and `secret: {"api_key": "…"}` in the JSON sent to stdin.
- To test a selected model, call `saber --json ops call runConnectionTest --params '{"kind":"ai_translate"}' --input -` with the same fields and the selected `model`. Check `data.success` before submitting translation.

Read `saber --json settings get` and build a single transaction for `saber --json settings apply --input -`:

| Entry | Fields to set |
| --- | --- |
| `settings` row `online_models` | Append to `payload.models` a card with `id` (a new UUID), `modelName`, `tags: ["text"]`, `extraBody: {}`, and `connection: {"id":"<connection UUID>","provider":"custom","baseUrl":"<endpoint>"}`. Set `payload.providerDefaults.custom` to the new connection and keep the other defaults. |
| `settings` row `translation` | Preserve the existing payload and set `payload.translation.provider` to `custom`. |
| `credentialEdits` | Add `{"domain":"online_model_connection","provider":"<connection UUID>","baseRevision":0,"clientRef":"new-card-key","secret":{"api_key":"…"}}`. |
| `providerSettings` row for domain `translation`, provider `custom` | Preserve the existing provider payload and set `payload.onlineModelId` to the new card UUID. The card connection supplies the credential. Omit `credentialEditRef` on this row. |

Use the current revision as `baseRevision` on existing rows and zero for a new provider row or credential. Reread settings and check the card binding after saving. Keep credentials in the private stdin stream or fill them using the web settings.
