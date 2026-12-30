import re
from datetime import date

DATE_FIELDS = {"visit", "interview", "handover"}
MONTHS = {
    "января": 1,
    "февраля": 2,
    "марта": 3,
    "апреля": 4,
    "мая": 5,
    "июня": 6,
    "июля": 7,
    "августа": 8,
    "сентября": 9,
    "октября": 10,
    "ноября": 11,
    "декабря": 12,
}
UNSPECIFIED = {"не указано", "не знаю", "пока не знаю", "не определился", "не определилась"}


def is_question(value: str) -> bool:
    return "?" in value or bool(
        re.match(
            r"\s*(?:возможн[аоы]|можно|есть ли|како[йеяв]|сколько|когда|где|почему|нужно ли)\b",
            value,
            re.IGNORECASE,
        )
    )


def explicit_readiness(value: str) -> bool:
    return not is_question(value) and bool(
        re.search(
            r"соглас(?:ен|на)|готов(?:а)?\b|подходит|не подходит|могу работать|"
            r"не могу работать|рассматриваю|предпочитаю|хочу работать|только удал[её]н",
            value,
            re.IGNORECASE,
        )
    )


def requests_summary(value: str) -> bool:
    """Require an explicit booking or application request in the current message."""
    if re.search(r"\b(?:не|пока не)\s+(?:хочу|нужно|надо|записыва|записывай|оформля|записываюсь)", value, re.I):
        return False
    return bool(re.search(
        r"\b(?:хочу|хотел[аи]?\s+бы|прошу|давайте|можно\s+меня)\s+"
        r"(?:меня\s+)?(?:записаться|записать\s+меня|записать|оформить\s+(?:заявку|обращение|запись)|"
        r"подготовить\s+(?:сводку|заявку|обращение))\b|"
        r"\b(?:запишите\s+меня|оформите\s+(?:заявку|обращение|запись)|"
        r"подготовьте\s+(?:сводку|заявку|обращение))\b|^\s*запишите\s+на\b",
        value, re.I,
    ))


def field_issue(key: str, value: str) -> str | None:
    """Validate stored values as well as fresh extraction and manual edits."""
    if value.lower().strip(" .") in UNSPECIFIED:
        return None
    if key == "budget":
        if (
            not re.search(r"\d", value)
            or is_question(value)
            and not re.search(r"бюджет|до\s+\d|\d\s*(?:млн|тыс|руб)", value, re.IGNORECASE)
        ):
            return "Укажите бюджет числом с валютой, например до 3 млн рублей, или «не знаю»."
        return None
    if key == "schedule":
        if not explicit_readiness(value):
            return "Уточните вашу готовность к графику и формату; вопрос об условиях можно задать отдельно."
        return None
    if key not in DATE_FIELDS:
        return None
    numeric = re.search(r"(?<!\d)(\d{1,2})[./-](\d{1,2})[./-](\d{4})(?!\d)", value)
    iso = re.search(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)", value)
    named = re.search(
        r"\b(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})\b",
        value.lower(),
    )
    try:
        if numeric:
            day, month, year = map(int, numeric.groups())
        elif iso:
            year, month, day = map(int, iso.groups())
        elif named:
            day, month, year = int(named[1]), MONTHS[named[2]], int(named[3])
        else:
            return "Уточните календарную дату с годом, например 16.01.2027."
        date(year, month, day)
    except ValueError:
        return "Такой календарной даты не существует. Укажите корректные день, месяц и год."
    times = re.findall(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", value)
    if any(not (0 <= int(h) <= 23 and 0 <= int(m) <= 59) for h, m in times):
        return "Некорректное время. Укажите часы от 00 до 23 и минуты от 00 до 59."
    if key != "handover" and not times:
        return "Укажите также время в формате ЧЧ:ММ, например 14:00."
    return None
