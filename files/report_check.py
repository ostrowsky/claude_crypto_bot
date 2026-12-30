"""Self-check of the finished morning report before it is sent (docs/specs/features/report-facts-1230-spec.md).

Reads the text the operator will see and the facts it was made from; returns the contradictions in words.
"""
from __future__ import annotations

import re


def agent_sum(text: str) -> tuple[int, int] | None:
    """(total printed, sum of the purposes printed) of the agent line."""
    m = re.search(r"успешных (\d+): ([^\n]*)", text)
    return (int(m[1]), sum(int(x) for x in re.findall(r" (\d+)(?=,|$)", m[2].strip()))) if m else None


def leaders_listed(text: str) -> tuple[int, int] | None:
    """(leaders announced, leaders listed)."""
    m = re.search(r"<b>Лидеры [\d-]+</b> \([^)]*?(\d+)\)[^\n]*((?:\n(?!\n|<b>)[^\n]*)*)", text)
    return (int(m[1]), len(re.findall(r"^• ", m[2], re.M))) if m else None


def repeated_names(text: str) -> list:
    out = []
    for m in re.finditer(r"(?:обновлены|без изменений) ([\w ,.-]+)", text):
        names = [x.strip() for x in m[1].split(",")]
        out += sorted({x for x in names if names.count(x) > 1})
    return out


ALARMS = re.compile(r"🚨 <b>Тревоги: (\d+)</b>[^\n]*((?:\n  • [^\n]*)*)")


def check_alarms(text: str) -> list:
    """[(check id, alarm line)] for every registered check marked as an anomaly or a failed calculation."""
    found = re.findall(r"^• (\S+): (АНОМАЛИЯ|ошибка расчёта) \([^)\n]*\)(?:: ([^\n]*))?", text, re.M)
    return [(i, f"проверка {i}: {s.lower()}" + (f" — {why}" if why else "")) for i, s, why in found]


def add_check_alarms(head: str, blocks: str) -> str:
    """The checks run after the alarms were counted: bring their anomalies into the list and the count."""
    new = [f"  • {line}" for _, line in check_alarms(blocks)]
    if not new:
        return head
    head = head.replace("👉 от тебя ничего не требуется", "👉 требуется проверка данных/метрик")
    m = ALARMS.search(head)
    if m:
        block = m[0].replace(f"Тревоги: {m[1]}<", f"Тревоги: {int(m[1]) + len(new)}<", 1)
        return head[:m.start()] + "\n".join([block, *new]) + head[m.end():]
    block = "\n".join([f"🚨 <b>Тревоги: {len(new)}</b>", *new])
    return head.replace("✅ Тревог нет", block, 1) if "✅ Тревог нет" in head else head + "\n\n" + block


def problems(text: str, facts: dict | None, curtail: dict | None) -> list:
    """What in the report contradicts the data or itself."""
    p, f = [], facts or {}
    if f.get("available"):
        t = f.get("trend") or {}
        lo, hi = t.get("lo95"), t.get("hi95")
        if "СТАЛО ЛУЧШЕ" in text and not (lo is not None and lo > 0) or "СТАЛО ХУЖЕ" in text and not (hi is not None and hi < 0):
            p.append("вывод о прогрессе не следует из интервала")
        if sum((f.get("stages") or {}).values()) != f.get("n"):
            p.append("исходы лидеров не складываются в их число")
        if (f.get("hits") or 0) < (f.get("entered") or 0):
            p.append("попаданий в лидеров меньше, чем входов в них")
    a, l = agent_sum(text), leaders_listed(text)
    if a and a[0] != a[1]:
        p.append(f"агент: вызовов {a[0]}, перечислено {a[1]}")
    if l and l[0] != l[1]:
        p.append(f"лидеров объявлено {l[0]}, перечислено {l[1]}")
    m = ALARMS.search(text)
    listed = m[2].count("\n  • ") if m else 0
    if m and int(m[1]) != listed:
        p.append(f"тревог объявлено {m[1]}, перечислено {listed}")
    lost = [i for i, line in check_alarms(text) if not m or line not in m[2]]
    if lost:
        p.append("аномалии проверок нет в тревогах: " + ", ".join(lost))
    if repeated_names(text):
        p.append("повтор имён: " + ", ".join(repeated_names(text)))
    if re.search(r"\b(?:nan|None|inf)\b", text):
        p.append("пустое значение в тексте")
    if any("неизвестно" in x and "неизвестно (" not in x for x in text.split("\n")):
        p.append("«неизвестно» без причины")
    n = re.search(r"нужно твоё решение \((\d+)\)", text)
    if bool(n) != ("pipeline_approve.py --hypothesis" in text):
        p.append("число решений не совпадает с блоком «что дальше»")
    if curtail and curtail.get("enabled") and ("impulse_speed: пауза включена" in text) != bool(curtail.get("curtailed")) and "impulse_speed: пауза" in text:
        p.append("состояние паузы impulse_speed не совпадает с файлом")
    return p
