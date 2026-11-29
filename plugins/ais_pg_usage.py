"""Read-only daily usage for the ais-pg channel's admin editor.

Set AIS_PG_DASHBOARD_KEY in the Zoaholic server environment, enable this
plugin on ais-pg, then use the existing balance refresh button.
"""

import asyncio
import os

import httpx

from core.plugins import register_balance_enricher, unregister_balance_enricher
from core.ui_slots.registry import register_ui_slot, unregister_ui_slot

PLUGIN_NAME = "ais_pg_usage"
STATUS_URL = "http://172.18.1.1:18802/api/status"
SLOT_ID = f"{PLUGIN_NAME}.card"
PLUGIN_INFO = {
    "name": PLUGIN_NAME,
    "version": "1.0.0",
    "description": "ais-pg 账号今日用量（只读，点击余额刷新）",
    "metadata": {"display_name": "ais-pg 今日用量", "category": "interceptors"},
}

KEY_HINT = """
export default function render({ el, data }) {
    el.replaceChildren();
    const title = document.createElement('strong');
    title.textContent = 'ais-pg 今日用量（北京时间 15:00 重置）';
    el.append(title);
    if (!Array.isArray(data) || !data.length) {
        const status = document.createElement('div');
        status.textContent = data === undefined ? '点击「余额」查询' : data === null ? '暂不可用' : '暂无账号';
        el.append(status);
        return;
    }
    const list = document.createElement('ul');
    for (const { name, count } of data) {
        const row = document.createElement('li');
        row.textContent = `${name} · ${count === null ? '暂不可用' : `${count} 次`}`;
        list.append(row);
    }
    el.append(list);
}
"""


async def _fetch_accounts(key):
    async with httpx.AsyncClient(timeout=3, trust_env=False, follow_redirects=False) as client:
        response = await client.get(STATUS_URL, headers={"Authorization": f"Bearer {key}"})
        response.raise_for_status()
        payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("accounts"), list):
        raise ValueError("Unexpected ais-pg status response")
    rows = []
    for index, account in enumerate(payload["accounts"], start=1):
        if not isinstance(account, dict):
            raise ValueError("Unexpected ais-pg account record")
        name = account.get("email")
        count = account.get("requestsCount")
        models = account.get("topModels")
        rows.append({
            "name": name.strip() if isinstance(name, str) and name.strip() else f"账号 {index}",
            "count": count if type(count) is int and count >= 0 else None,
            "models": [
                {"model": m["model"], "count": m["count"]}
                for m in (models if isinstance(models, list) else [])
                if isinstance(m, dict) and isinstance(m.get("model"), str) and type(m.get("count")) is int
            ],
        })
    return rows


async def enrich_balance(result, engine, provider):
    if provider.get("provider") != "ais-pg":
        return result
    key = os.getenv("AIS_PG_DASHBOARD_KEY", "").strip()
    rows = None
    if key:
        try:
            rows = await asyncio.wait_for(_fetch_accounts(key), timeout=4)
        except (httpx.HTTPError, TimeoutError, ValueError):
            pass  # Do not expose upstream bodies, credential errors, or a fake zero count.
    return {**result, "extensions": {**(result.get("extensions") or {}), PLUGIN_NAME: rows}}


def setup(manager):
    register_balance_enricher(PLUGIN_NAME, enrich_balance, plugin_name=PLUGIN_NAME, overwrite=True)
    register_ui_slot(
        slot_id=SLOT_ID, slot=PLUGIN_NAME, script=KEY_HINT, source=PLUGIN_NAME,
        auth_types=["api_key"], enabled_plugin=PLUGIN_NAME,
    )


def teardown(manager):
    unregister_balance_enricher(PLUGIN_NAME)
    unregister_ui_slot(SLOT_ID)
