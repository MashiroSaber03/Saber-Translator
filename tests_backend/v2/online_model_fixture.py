from uuid import uuid4

from src.backend_v2.storage.platform_repositories import CredentialEdit, SettingMutation, SettingsRepository


def add_model_card(
    settings: SettingsRepository, provider: str, model: str, operation: str, *,
    api_key: str | None = None, base_url: str = "", extra_body: dict | None = None,
) -> str:
    saved = settings.load(domains=("online_models",))["settings"]
    catalog = saved[0]["payload"] if saved else {"providerDefaults": {}, "models": []}
    connection = {"id": str(uuid4()), "provider": provider, "baseUrl": base_url}
    card_id = str(uuid4())
    catalog["models"].append({"id": card_id, "connection": connection, "modelName": model,
                              "operation": operation, "extraBody": extra_body or {}})
    revision = saved[0]["revision"] if saved else 0
    edit = () if api_key is None else (
        CredentialEdit("online_model_connection", connection["id"], {"api_key": api_key}, 0),
    )
    settings.save_transaction(settings=(SettingMutation("online_models", catalog, revision),), credentials_edits=edit)
    return card_id
