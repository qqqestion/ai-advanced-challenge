"""Hardcoded exemplar queries used by the embedding-first router."""
from __future__ import annotations

INTENT_QUERY_MAP: dict[str, list[str]] = {
    "ORDER_STATUS": [
        "где мой заказ",
        "какой статус моего заказа",
        "когда доставят заказ",
        "хочу узнать где посылка",
        "отследите мой заказ",
        "заказ еще не приехал",
    ],
    "REFUND": [
        "хочу вернуть деньги",
        "как оформить возврат",
        "нужен возврат средств",
        "отмените заказ и верните оплату",
        "когда придут деньги за возврат",
        "верните деньги на карту",
    ],
    "HUMAN": [
        "соедините с оператором",
        "хочу поговорить с человеком",
        "позовите сотрудника поддержки",
        "переключите на живого человека",
        "мне нужен оператор",
        "оператор пожалуйста",
        "можно связаться с менеджером",
    ],
}

STAGE1_INTENTS: tuple[str, ...] = tuple(INTENT_QUERY_MAP.keys())
STAGE2_INTENTS: tuple[str, ...] = (
    "ORDER_STATUS",
    "REFUND",
    "HUMAN",
    "COMPLEX_ISSUE",
    "SPAM",
)
