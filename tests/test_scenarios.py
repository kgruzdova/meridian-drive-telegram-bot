import asyncio
from dataclasses import asdict

import pytest

from meridian_bot.domain import DISCLAIMER, Draft, EditDecision, FieldUpdate, Role, Route, RoutePlan
from meridian_bot.llm import LLMError
from meridian_bot.service import BotService, clean_answer, summary
from meridian_bot.storage import Store


def test_answer_drops_unavailable_specialist_offer():
    answer = "Список оборудования в базе не указан. Хотите, я помогу сформулировать вопрос специалисту о составе комплектации?"
    assert clean_answer(answer) == "Список оборудования в базе не указан."


def test_test_drive_summary_hides_purchase_fields_without_deleting_them():
    draft = Draft("sales", {
        "goal": "тест-драйв", "car": "Norda X6 Family", "visit": "16.01.2027 в 15:00",
        "budget": "до 2800000 рублей", "trade_in": "есть автомобиль",
    })
    result = summary(draft).text
    assert "Стоимость тест-драйва: бесплатно" in result
    assert "16.01.2027 в 15:00" in result
    assert "Бюджет" not in result and "trade-in" not in result
    assert "Запись не подтверждена" in result
    assert draft.fields["budget"] == "до 2800000 рублей"


async def test_test_drive_request_overrides_previous_purchase_goal(store):
    state = store.load(10)
    state.drafts["sales"] = Draft("sales", {"goal": "покупка", "budget": "3 млн"})
    store.save(10, state)
    gateway = ScriptedGateway(plan(route(Role.SALES, {"car": "X6"}, offer=True)))
    app = BotService(store, gateway)
    offered = await send(app, "Хочу записаться на тест-драйв X6")
    result = await click(app, offered[-1].buttons[0][0])
    assert "Стоимость тест-драйва: бесплатно" in result[0].text
    assert "Бюджет:" not in result[0].text
    assert store.load(10).drafts["sales"].fields["budget"] == "3 млн"


def route(role, updates=None, offer=False, resume=False, query="Вопрос"):
    return Route(
        role=role,
        query=query,
        updates=[FieldUpdate(key=k, value=v) for k, v in (updates or {}).items()],
        offer_summary=offer,
        resume=resume,
    )


class ScriptedGateway:
    """Predictable test double; never used in the running bot."""

    def __init__(self, *plans):
        self.plans = list(plans)
        self.calls = []
        self.inputs = []
        self.fail_answer = False
        self.edit_action = "value"

    async def classify_edit(self, text, role, key):
        return EditDecision(action=self.edit_action, clarification=None)

    async def route(self, text, state):
        self.inputs.append(text)
        return self.plans.pop(0)

    async def answer(self, role, query, state):
        self.calls.append((role, asdict(state)))
        await asyncio.sleep(0)
        if self.fail_answer:
            raise LLMError("Ответ модели недоступен.")
        return {
            Role.SALES: "Norda X6 стоит 2 890 000 ₽ в учебном каталоге.",
            Role.HR: "Для H03 опыт не обязателен.",
            Role.SERVICE: "ТО X6 стоит 18 900 ₽ по учебному прайсу.",
        }[role]


def plan(*routes):
    return RoutePlan(routes=list(routes), clarification=None)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "sessions.sqlite3")


async def send(service, text, event="1", chat=10):
    return await service.dispatch(chat, "text", text, event)


async def click(service, button, event="button", chat=10):
    return await service.dispatch(chat, "callback", button.data, event)


async def test_start_keeps_existing_drafts(store):
    service = BotService(store, ScriptedGateway())
    state = store.load(10)
    state.drafts["sales"] = Draft("sales", {"budget": "3 млн"})
    store.save(10, state)
    result = await send(service, "/start")
    assert "вымышлены" in result[0].text
    assert "черновик" not in result[0].text.lower()
    assert store.load(10).drafts["sales"].fields["budget"] == "3 млн"


async def test_first_question_without_button_and_no_full_form(store):
    gateway = ScriptedGateway(plan(route(Role.SERVICE, query="Цена ТО?")))
    result = await send(BotService(store, gateway), "Цена ТО?")
    assert "18 900" in result[-1].text
    assert not store.load(10).drafts
    assert "учебн" not in result[-1].text.lower()


@pytest.mark.parametrize("message", [
    "Нужен новый семейный кроссовер до 3 млн рублей",
    "Сколько стоит тест-драйв X6?",
    "Какие вакансии открыты?",
    "Можно записаться на ТО в выходные?",
    "Не хочу записываться, сколько стоит ТО?",
])
async def test_ordinary_questions_never_offer_summary_even_if_router_flags_it(store, message):
    gateway = ScriptedGateway(plan(route(Role.SALES, {"car": "X6"}, offer=True)))
    result = await send(BotService(store, gateway), message)
    assert all(not reply.buttons for reply in result)
    assert store.load(10).pending is None


@pytest.mark.parametrize("message", [
    "Хочу записаться на тест-драйв X6",
    "Запишите на тест-драйв X6",
    "Оформите обращение по X6",
    "Прошу оформить заявку на X6",
])
async def test_explicit_request_can_offer_summary(store, message):
    gateway = ScriptedGateway(plan(route(Role.SALES, {"car": "X6"}, offer=True)))
    result = await send(BotService(store, gateway), message)
    assert result[-1].buttons


async def test_ambiguous_booking_does_not_create_draft(store):
    gateway = ScriptedGateway(RoutePlan(routes=[], clarification="На тест-драйв или в сервис?"))
    result = await send(BotService(store, gateway), "Хочу записаться")
    assert result[-1].text == "На тест-драйв или в сервис?"
    assert store.load(10).active is None


async def test_context_switch_return_and_restart(store):
    gateway = ScriptedGateway(
        plan(route(Role.SALES, {"budget": "3 млн", "car": "X6"}, query="X6 до 3 млн")),
        plan(route(Role.SERVICE, {"car": "X6"}, query="ТО X6?")),
        plan(route(Role.SALES, resume=True, query="Вернёмся к покупке")),
    )
    service = BotService(store, gateway)
    await send(service, "X6 до 3 млн", "1")
    await send(service, "ТО X6?", "2")
    restarted = BotService(Store(store.path), gateway)
    result = await send(restarted, "Вернёмся к покупке", "3")
    state = store.load(10)
    assert state.active == "sales"
    assert state.drafts["sales"].fields["budget"] == "3 млн"
    assert "budget" not in state.drafts["service"].fields
    assert all(not r.buttons for r in result)
    assert all("черновик" not in r.text.lower() for r in result)
    assert len(state.histories["sales"]) == 4


async def test_two_departments_one_message(store):
    gateway = ScriptedGateway(
        plan(
            route(Role.SALES, {"budget": "3 млн"}, query="Покупка до 3 млн"),
            route(Role.HR, {"vacancy": "H03", "budget": "3 млн"}, query="Есть H03?"),
        )
    )
    result = await send(BotService(store, gateway), "Покупка до 3 млн и есть H03?")
    assert any(r.text.startswith("Продажи\n") for r in result)
    assert any(r.text.startswith("HR\n") for r in result)
    assert "budget" not in store.load(10).drafts["hr"].fields


async def test_summary_requires_consent_and_is_deterministic(store):
    gateway = ScriptedGateway(plan(route(Role.SALES, {"car": "X6"}, offer=True)))
    service = BotService(store, gateway)
    result = await send(service, "Хочу записаться на X6")
    assert result[-1].buttons
    assert DISCLAIMER not in result[-1].text
    result = await click(service, result[-1].buttons[0][0])
    assert DISCLAIMER in result[0].text
    assert "Бюджет: не указано" in result[0].text
    assert "[Тестовый клиент]" in result[0].text
    assert store.load(10).drafts["sales"].status == "prepared"


async def test_text_yes_and_no(store):
    gateway = ScriptedGateway(plan(route(Role.HR, {"vacancy": "H03"}, offer=True)))
    service = BotService(store, gateway)
    await send(service, "Хочу записаться на интервью H03")
    result = await send(service, "Нет", "2")
    assert "пока не готовим" in result[0].text
    await send(service, "/request", "3")
    result = await send(service, "Да", "4")
    assert DISCLAIMER in result[0].text


async def test_edit_finish_cancel_and_stale_buttons(store):
    gateway = ScriptedGateway(plan(route(Role.SALES, {"car": "X6"}, offer=True)))
    service = BotService(store, gateway)
    offered = await send(service, "Запишите на X6")
    prepared = await click(service, offered[-1].buttons[0][0], "2")
    old_finish = prepared[0].buttons[0][1]
    fields = await click(service, prepared[0].buttons[0][0], "3")
    # second field is car
    await click(service, fields[0].buttons[1][0], "4")
    changed = await send(service, "Norda S4", "5")
    assert "Модель или ID автомобиля: Norda S4" in changed[0].text
    stale = await click(service, old_finish, "6")
    assert "устарела" in stale[0].text
    done = await click(service, changed[0].buttons[0][1], "7")
    assert "не выполнялись" in done[0].text
    assert store.load(10).drafts["sales"].status == "completed"
    stale = await click(service, changed[0].buttons[1][0], "8")
    assert "устарела" in stale[0].text


async def test_cancellation_preserves_conversation_and_old_draft(store):
    gateway = ScriptedGateway(
        plan(route(Role.HR, {"vacancy": "H03"}, offer=True)),
        plan(route(Role.HR, {"vacancy": "H01"})),
    )
    service = BotService(store, gateway)
    result = await send(service, "Оформите обращение по H03")
    cancelled = await click(service, result[-1].buttons[1][0])
    assert "отменён" in cancelled[0].text
    assert store.load(10).drafts["hr"].fields["vacancy"] == "H03"
    await send(service, "Теперь H01", "3")
    state = store.load(10)
    assert state.archive[0]["status"] == "cancelled"
    assert state.drafts["hr"].fields["vacancy"] == "H01"


async def test_duplicate_update_and_user_isolation(store):
    gateway = ScriptedGateway(plan(route(Role.SALES, {"budget": "3 млн"})))
    service = BotService(store, gateway)
    await send(service, "3 млн", "1", 10)
    assert await send(service, "3 млн", "1", 10) == []
    assert not store.load(11).drafts
    assert not service._locks


async def test_model_failure_does_not_partially_save(store):
    gateway = ScriptedGateway(plan(route(Role.HR, {"vacancy": "H03"})))
    gateway.fail_answer = True
    service = BotService(store, gateway)
    result = await send(service, "H03")
    assert "недоступен" in result[0].text
    assert not store.load(10).drafts
    assert not store.load(10).seen_events


async def test_fake_extracted_values_are_ignored(store):
    gateway = ScriptedGateway(plan(route(Role.SALES, {"budget": "1 рубль", "car": "X6"})))
    await send(BotService(store, gateway), "Нужен X6")
    assert store.load(10).drafts["sales"].fields == {"car": "X6"}


async def test_hr_license_is_not_collected_for_operator(store):
    gateway = ScriptedGateway(plan(route(Role.HR, {"vacancy": "H03", "license": "B"})))
    await send(BotService(store, gateway), "H03, есть B")
    assert "license" not in store.load(10).drafts["hr"].fields


@pytest.mark.parametrize("text", ["Отказали тормоза", "Тормоза не работают", "Автомобиль горит"])
async def test_emergency_preempts_llm_and_collection(store, text):
    gateway = ScriptedGateway()
    service = BotService(store, gateway)
    result = await send(service, text)
    assert "небезопасно" in result[0].text
    assert not gateway.inputs
    assert not store.load(10).drafts


async def test_contacts_hidden_before_model_and_database(store):
    gateway = ScriptedGateway(plan(route(Role.SALES)))
    service = BotService(store, gateway)
    await send(service, "Позвоните +7 (900) 123-45-67, client@example.com")
    assert "123-45-67" not in gateway.inputs[0]
    assert "client@example.com" not in gateway.inputs[0]
    with store.connect() as db:
        payload = db.execute("SELECT body FROM sessions").fetchone()[0]
    assert "123-45-67" not in payload


@pytest.mark.parametrize(
    "text,expected", [("", "текстом"), ("a" * 4001, "длинное"), ("/unknown", "Неизвестная")]
)
async def test_invalid_text_without_model(store, text, expected):
    result = await send(BotService(store, ScriptedGateway()), text)
    assert expected in result[-1].text


async def test_concurrent_messages_serialized_per_chat(store):
    gateway = ScriptedGateway(plan(route(Role.SALES)), plan(route(Role.HR)))
    service = BotService(store, gateway)
    await asyncio.gather(send(service, "Первый", "1"), send(service, "Второй", "2"))
    assert store.load(10).seen_events == ["1", "2"]
    assert store.load(10).active == "hr"


async def test_back_and_role_button_leave_field_editing(store):
    service = BotService(store, ScriptedGateway())
    state = store.load(10)
    state.active = "sales"
    state.drafts["sales"] = Draft("sales", {"car": "X6"}, "editing")
    state.editing = ["sales", "car"]
    store.save(10, state)
    await send(service, "Вакансии")
    assert store.load(10).editing is None
    assert store.load(10).active == "hr"


@pytest.mark.parametrize("when", ["завтра в 15:00", "в субботу", "через 3 дня", "через неделю"])
async def test_relative_visit_requires_calendar_date(store, when):
    gateway = ScriptedGateway(plan(route(Role.SALES, {"car": "X6", "visit": when}, offer=True)))
    service = BotService(store, gateway)
    result = await send(service, f"Запишите на X6 {when}")
    assert "календарную дату" in result[-1].text
    assert store.load(10).drafts["sales"].status != "prepared"
    result = await send(service, "16.01.2027 в 15:00", "3")
    assert DISCLAIMER not in result[0].text
    result = await click(service, result[0].buttons[0][0], "4")
    assert "16.01.2027 в 15:00" in result[0].text
    assert DISCLAIMER in result[0].text


@pytest.mark.parametrize(
    "when",
    [
        "31.02.2027 в 15:99",
        "29.02.2027 в 15:00",
        "16.01.2027 в 24:00",
        "16.01.2027 в 15:99",
        "31 апреля 2027 в 12:00",
        "16.01.2027",
    ],
)
async def test_invalid_extracted_date_never_saved_or_prepared(store, when):
    gateway = ScriptedGateway(plan(route(Role.SALES, {"car": "X6", "visit": when}, offer=True)))
    service = BotService(store, gateway)
    result = await send(service, f"Тест-драйв X6 {when}")
    assert DISCLAIMER not in result[-1].text
    assert "visit" not in store.load(10).drafts["sales"].fields
    result = await send(service, "16.01.2027 14:00", "2")
    assert "подготовить" in result[0].text
    result = await send(service, "Да", "3")
    assert "16.01.2027 14:00" in result[0].text


async def test_invalid_manual_date_preserves_old_value_and_requires_retry(store):
    state = store.load(10)
    state.active = "sales"
    state.drafts["sales"] = Draft("sales", {"visit": "16.01.2027 14:00"}, "editing")
    state.editing = ["sales", "visit"]
    store.save(10, state)
    service = BotService(store, ScriptedGateway())
    result = await send(service, "31.02.2027 15:99")
    assert DISCLAIMER not in result[0].text
    assert store.load(10).drafts["sales"].fields["visit"] == "16.01.2027 14:00"
    assert store.load(10).editing == ["sales", "visit"]
    result = await send(service, "18.01.2027 12:00", "2")
    assert DISCLAIMER in result[0].text


async def test_preexisting_prepared_bad_date_is_revalidated(store):
    state = store.load(10)
    state.active = "sales"
    state.drafts["sales"] = Draft("sales", {"visit": "31.02.2027 15:99"}, "prepared")
    store.save(10, state)
    result = await send(BotService(store, ScriptedGateway()), "/request")
    assert "не существует" in result[-1].text
    assert store.load(10).drafts["sales"].status == "editing"


@pytest.mark.parametrize(
    "text", ["Есть удалённая работа?", "Ищу работу на дому", "А сколько стоит ТО?"]
)
async def test_question_during_edit_preserves_budget_and_can_resume(store, text):
    gateway = ScriptedGateway(plan(route(Role.HR, query=text)))
    gateway.edit_action = "question"
    state = store.load(10)
    state.active = "sales"
    state.editing = ["sales", "budget"]
    state.drafts["sales"] = Draft("sales", {"budget": "3 млн"}, "editing")
    store.save(10, state)
    service = BotService(store, gateway)
    await send(service, text)
    assert store.load(10).drafts["sales"].fields["budget"] == "3 млн"
    # Paused editing survives a process restart.
    service = BotService(Store(store.path), gateway)
    result = await send(service, "Подобрать автомобиль", "2")
    assert result[0].buttons[0][0].text == "Продолжить редактирование"
    await click(service, result[0].buttons[0][0], "3")
    result = await send(service, "до 2 млн рублей", "4")
    assert "Бюджет: до 2 млн рублей" in result[0].text


async def test_uncertain_edit_and_failure_do_not_replace_value(store):
    gateway = ScriptedGateway()
    gateway.edit_action = "clarify"
    state = store.load(10)
    state.active = "sales"
    state.editing = ["sales", "car"]
    state.drafts["sales"] = Draft("sales", {"car": "X6"}, "editing")
    store.save(10, state)
    await send(BotService(store, gateway), "Другой вариант")
    assert store.load(10).drafts["sales"].fields["car"] == "X6"
    assert store.load(10).editing == ["sales", "car"]


async def test_role_selection_keeps_context_without_resume_prompt(store):
    state = store.load(10)
    state.active = "hr"
    state.drafts["hr"] = Draft("hr", {"vacancy": "H03"})
    store.save(10, state)
    gateway = ScriptedGateway()
    service = BotService(store, gateway)
    result = await send(service, "Вакансии")
    assert all(not r.buttons for r in result)
    assert store.load(10).pending is None
    restarted = BotService(Store(store.path), gateway)
    result = await send(restarted, "/request", "2")
    assert "подготовить сводку" in result[0].text
    assert "продолжить" not in result[0].text.lower()
    result = await send(restarted, "Да", "3")
    assert DISCLAIMER in result[0].text
    assert not gateway.inputs


async def test_new_topic_clears_old_resume_consent(store):
    state = store.load(10)
    state.drafts["hr"] = Draft("hr", {"vacancy": "H03"})
    store.save(10, state)
    gateway = ScriptedGateway(plan(route(Role.SERVICE)), plan(route(Role.SERVICE)))
    service = BotService(store, gateway)
    await send(service, "Вакансии")
    await send(service, "Цена ТО?", "2")
    result = await send(service, "Да", "3")
    assert store.load(10).pending is None
    assert store.load(10).drafts["hr"].status == "collecting"
    assert all(DISCLAIMER not in r.text for r in result)


async def test_stale_text_consent_is_not_applied(store):
    state = store.load(10)
    state.drafts["hr"] = Draft("hr", {"vacancy": "H03"})
    store.save(10, state)
    service = BotService(store, ScriptedGateway())
    await send(service, "Вакансии")
    await send(service, "/request", "offer")
    state = store.load(10)
    state.drafts["hr"].touch()
    store.save(10, state)
    result = await send(service, "Да", "2")
    assert "устарело" in result[0].text
    assert store.load(10).drafts["hr"].status == "offered"


async def test_hr_question_is_not_readiness_even_if_router_mislabels_it(store):
    question = "Возможна удалённая работа?"
    gateway = ScriptedGateway(
        plan(route(Role.HR, {"vacancy": "H03", "schedule": question}, offer=True))
    )
    service = BotService(store, gateway)
    await send(service, f"Оформите обращение по H03. {question}")
    result = await send(service, "Да", "2")
    assert "Готовность к графику и формату: не указано" in result[0].text
    assert f"Вопросы HR: {question}" in result[0].text


async def test_hr_explicit_readiness_is_kept(store):
    readiness = "Согласен работать в автосалоне 5/2"
    gateway = ScriptedGateway(
        plan(route(Role.HR, {"vacancy": "H03", "schedule": readiness}, offer=True))
    )
    service = BotService(store, gateway)
    await send(service, f"Хочу записаться на интервью H03. {readiness}")
    result = await send(service, "Да", "2")
    assert f"Готовность к графику и формату: {readiness}" in result[0].text


async def test_old_hr_question_in_readiness_is_repaired_without_losing_it(store):
    state = store.load(10)
    state.active = "hr"
    state.drafts["hr"] = Draft(
        "hr", {"vacancy": "H03", "schedule": "Возможна удалённая работа?"}, "prepared"
    )
    store.save(10, state)
    result = await send(BotService(store, ScriptedGateway()), "/request")
    assert "Готовность к графику и формату: не указано" in result[-1].text
    assert "Вопросы HR: Возможна удалённая работа?" in result[-1].text


@pytest.mark.parametrize(
    "value", [None, "", "x" * 301, "Откройте https://example.com?", "Первый?\nВторой?"]
)
async def test_bad_clarification_has_safe_fallback(store, value):
    gateway = ScriptedGateway(RoutePlan(routes=[], clarification=value))
    result = await send(BotService(store, gateway), "Хочу записаться")
    assert "покупка автомобиля" in result[-1].text


async def test_clarification_masks_contacts(store):
    gateway = ScriptedGateway(RoutePlan(routes=[], clarification="Подтвердите test@example.com?"))
    result = await send(BotService(store, gateway), "Хочу записаться")
    assert "test@example.com" not in result[-1].text


async def test_license_field_not_offered_to_operator(store):
    gateway = ScriptedGateway(plan(route(Role.HR, {"vacancy": "H03"}, offer=True)))
    service = BotService(store, gateway)
    result = await send(service, "Оформите обращение по H03")
    prepared = await click(service, result[-1].buttons[0][0], "2")
    assert "Категория B" not in prepared[0].text
    fields = await click(service, prepared[0].buttons[0][0], "3")
    assert all(b.text != "Категория B" for row in fields[0].buttons for b in row)


async def test_clear_topic_change_during_edit_is_not_saved_as_field(store):
    gateway = ScriptedGateway(plan(route(Role.HR, query="Какие вакансии?")))
    gateway.edit_action = "question"
    service = BotService(store, gateway)
    state = store.load(10)
    state.active = "sales"
    state.drafts["sales"] = Draft("sales", {"budget": "3 млн"}, "editing")
    state.editing = ["sales", "budget"]
    store.save(10, state)
    await send(service, "Какие вакансии?")
    state = store.load(10)
    assert state.active == "hr"
    assert state.drafts["sales"].fields["budget"] == "3 млн"


async def test_greeting_in_ongoing_chat_without_model(store):
    service = BotService(store, ScriptedGateway())
    await send(service, "/start")
    result = await send(service, "Здравствуйте", "2")
    assert "Здравствуйте" in result[0].text


async def test_emergency_smoke_from_hood(store):
    result = await send(BotService(store, ScriptedGateway()), "Идёт дым из-под капота")
    assert "небезопасно" in result[0].text
