import asyncio
import copy
import re
from dataclasses import asdict

from .domain import (
    DISCLAIMER,
    FIELDS,
    LABELS,
    ROLE_BUTTONS,
    WELCOME,
    Button,
    Draft,
    Reply,
    Role,
    Session,
)
from .llm import Gateway, LLMError
from .privacy import EMERGENCY_REPLY, emergency, redact
from .storage import Store
from .validation import DATE_FIELDS, explicit_readiness, field_issue, is_question

ACTIVE_STATUSES = {"collecting", "offered", "prepared", "editing"}
YES = {"да", "давай", "давайте", "подготовить", "подготовь", "согласен", "согласна"}
NO = {"нет", "не надо", "не нужно"}


def relevant_fields(draft: Draft) -> dict[str, str]:
    fields = dict(FIELDS[Role(draft.role)])
    if draft.role == Role.HR:
        vacancy = draft.fields.get("vacancy", "").lower()
        if "h01" not in vacancy and "продаж" not in vacancy:
            fields.pop("license")
    return fields


def clarification(value: str | None) -> str:
    fallback = "Уточните, пожалуйста: вас интересует покупка автомобиля, вакансии или обслуживание?"
    if not value or not value.strip() or len(value) > 300 or "\n" in value:
        return fallback
    value = redact(value.strip())
    if (
        value.count("?") != 1
        or not value.endswith("?")
        or re.search(r"https?://|www\.|/\w+", value)
    ):
        return fallback
    return value


def clear_pending(state: Session) -> None:
    state.pending = state.pending_action = state.pending_token = None


def expect(state: Session, action: str, draft: Draft) -> None:
    state.pending, state.pending_action, state.pending_token = draft.role, action, draft.token


def action_button(action: str, draft: Draft, label: str) -> Button:
    return Button(label, f"d:{action}:{draft.role}:{draft.token}")


def summary(draft: Draft) -> Reply:
    role = Role(draft.role)
    person = "[Тестовый кандидат]" if role == Role.HR else "[Тестовый клиент]"
    lines = [f"Учебная сводка: {LABELS[role]}", person, ""]
    for key, label in relevant_fields(draft).items():
        lines.append(f"{label}: {draft.fields.get(key) or 'не указано'}")
    lines.extend(["", "Время указано по Екатеринбургу, UTC+5.", "", DISCLAIMER])
    return Reply(
        "\n".join(lines),
        [
            [action_button("edit", draft, "Изменить"), action_button("finish", draft, "Завершить")],
            [action_button("cancel", draft, "Отменить заявку")],
        ],
    )


def offer(draft: Draft) -> Reply:
    draft.status = "offered"
    draft.touch()
    return Reply(
        f"{LABELS[Role(draft.role)]}: подготовить сводку обращения?",
        [
            [action_button("prepare", draft, "Подготовить сводку")],
            [action_button("cancel", draft, "Отменить заявку")],
        ],
    )


class BotService:
    def __init__(self, store: Store, llm: Gateway, max_chars: int = 4000):
        self.store, self.llm, self.max_chars = store, llm, max_chars
        # Entries are released when a chat becomes idle, including cancellation.
        self._locks: dict[int, tuple[asyncio.Lock, int]] = {}

    async def dispatch(self, chat_id: int, kind: str, content: str, event_id: str) -> list[Reply]:
        lock, users = self._locks.get(chat_id, (asyncio.Lock(), 0))
        self._locks[chat_id] = (lock, users + 1)
        try:
            async with lock:
                state = self.store.load(chat_id)
                if event_id in state.seen_events:
                    return []
                working = copy.deepcopy(state)
                try:
                    replies = (
                        await self._text(working, content)
                        if kind == "text"
                        else self._callback(working, content)
                    )
                except LLMError as exc:
                    # No partial changes on a failed route/answer call.
                    return [Reply(str(exc))]
                working.seen_events = (working.seen_events + [event_id])[-100:]
                self.store.save(chat_id, working)
                return replies
        finally:
            _, users = self._locks[chat_id]
            if users == 1:
                self._locks.pop(chat_id)
            else:
                self._locks[chat_id] = (lock, users - 1)

    def _select(self, state: Session, role: Role) -> list[Reply]:
        if state.editing:
            state.paused_edits[state.editing[0]] = state.editing[1]
        state.active, state.editing = role, None
        clear_pending(state)
        draft = state.drafts.get(role)
        if draft and draft.status in ACTIVE_STATUSES:
            if role in state.paused_edits:
                return [self._edit_offer(draft)]
            expect(state, "resume", draft)
            return [
                Reply(
                    f"{LABELS[role]}: есть незавершённый черновик. Продолжить его?",
                    [
                        [action_button("resume", draft, "Продолжить черновик")],
                        [action_button("cancel", draft, "Отменить заявку")],
                    ],
                )
            ]
        return [Reply(f"Выбран отдел «{LABELS[role]}». Что вас интересует?")]

    def _request(self, state: Session, role: Role) -> list[Reply]:
        draft = state.drafts.get(role)
        if not draft or draft.status not in ACTIVE_STATUSES or not draft.fields:
            return [Reply("Сначала опишите, по какому вопросу хотите подготовить обращение.")]
        state.active, state.editing = role, None
        if draft.status == "prepared":
            clear_pending(state)
            return self._prepare(state, draft)
        result = offer(draft)
        expect(state, "prepare", draft)
        return [result]

    def _edit_offer(self, draft: Draft) -> Reply:
        return Reply(
            f"В отделе «{LABELS[Role(draft.role)]}» сохранено незавершённое редактирование.",
            [[action_button("resume_edit", draft, "Продолжить редактирование")]],
        )

    def _ask_field(self, state: Session, draft: Draft, key: str, issue: str) -> Reply:
        draft.status = "editing"
        draft.touch()
        clear_pending(state)
        state.editing = [draft.role, key]
        return Reply(
            f"{FIELDS[Role(draft.role)][key]}: {issue} "
            "Время по Екатеринбургу, UTC+5. /back возвращает к черновику."
        )

    def _prepare(self, state: Session, draft: Draft) -> list[Reply]:
        # Also repair old drafts: a question cannot establish a candidate's readiness.
        schedule = draft.fields.get("schedule") if draft.role == Role.HR else None
        if schedule and not explicit_readiness(schedule) and is_question(schedule):
            previous = draft.fields.get("questions", "")
            draft.fields["questions"] = (previous + " " + schedule).strip()[:400]
            draft.fields.pop("schedule")
        for key, value in draft.fields.items():
            if issue := field_issue(key, value):
                state.editing_prepare = True
                return [self._ask_field(state, draft, key, issue)]
        clear_pending(state)
        state.editing = None
        state.paused_edits.pop(draft.role, None)
        draft.status = "prepared"
        draft.touch()
        return [summary(draft)]

    async def _text(self, state: Session, raw: str) -> list[Reply]:
        raw = raw.strip()
        if not raw:
            return [Reply("Напишите вопрос текстом или выберите отдел.")]
        if len(raw) > self.max_chars:
            return [Reply(f"Сообщение слишком длинное. Отправьте до {self.max_chars} символов.")]
        text = redact(raw)
        command = text.split()[0].split("@")[0].lower()
        prefix = []
        if command == "/start":
            state.welcomed = True
            extra = (
                "\nСохранённые черновики доступны через выбор отдела или /request."
                if state.drafts
                else ""
            )
            return [Reply(WELCOME + extra)]
        if command == "/help":
            return [
                Reply(
                    "Пишите вопросы о покупке, работе или сервисе в одном чате. "
                    "Можно переключать отдел кнопками. /request показывает текущий черновик "
                    "или предлагает подготовить сводку, /cancel отменяет текущую заявку. "
                    "Во время редактирования /back возвращает к черновику. "
                    "Это учебный бот, реальные контакты и документы не нужны. "
                    "Переписка и черновики сохраняются локально; текст вопросов передаётся модели API. "
                    "Ничего не отправляется сотрудникам."
                )
            ]
        if emergency(text):
            clear_pending(state)
            if state.editing:
                state.paused_edits[state.editing[0]] = state.editing[1]
            state.editing = None
            state.active = Role.SERVICE
            return [Reply(EMERGENCY_REPLY)]
        if text.lower().strip(" .!?") in {
            "привет",
            "здравствуйте",
            "добрый день",
            "добрый вечер",
            "доброе утро",
        }:
            first = not state.welcomed
            state.welcomed = True
            return [Reply(WELCOME if first else "Здравствуйте! Какой вопрос вас интересует?")]
        if not state.welcomed:
            state.welcomed = True
            prefix = [Reply("Это учебная демонстрация «Меридиан Драйв» с вымышленными данными.")]
        if raw != text:
            prefix.append(
                Reply(
                    "Похожие на контакты или секреты данные скрыты. Продолжим на тестовых данных."
                )
            )
        if text in ROLE_BUTTONS:
            return prefix + self._select(state, ROLE_BUTTONS[text])
        if command == "/request":
            if state.active:
                return prefix + self._request(state, Role(state.active))
            return prefix + [Reply("Выберите отдел для сводки: продажи, HR или сервис.")]
        if command in {"/cancel", "/back"}:
            clear_pending(state)
            state.editing = None
            state.paused_edits.pop(state.active, None)
            draft = state.drafts.get(state.active)
            if not draft or draft.status not in ACTIVE_STATUSES:
                return prefix + [Reply("В текущем отделе нет активного черновика.")]
            if command == "/back":
                draft.status = "collecting"
                return prefix + [
                    Reply("Вернулись к черновику. Его можно продолжить или открыть через /request.")
                ]
            draft.status = "cancelled"
            draft.touch()
            return prefix + [
                Reply("Текущий черновик отменён. Можем продолжить разговор. Отправки не было.")
            ]
        if text.startswith("/"):
            return prefix + [
                Reply("Неизвестная команда. Доступны /start, /help, /request, /cancel и /back.")
            ]
        normalized = text.lower().strip(" .!?")
        if state.pending and normalized in YES | NO:
            role = state.pending
            action, token = state.pending_action, state.pending_token
            clear_pending(state)
            draft = state.drafts.get(role)
            if not draft or draft.token != token or draft.status not in ACTIVE_STATUSES:
                return prefix + [
                    Reply("Предложение устарело. Откройте актуальный черновик через /request.")
                ]
            if normalized in NO:
                return prefix + [
                    Reply(
                        "Сводку пока не готовим. Можете продолжить задавать вопросы."
                        if action == "prepare"
                        else "Черновик пока не продолжаем. Можете задать другой вопрос."
                    )
                ]
            if action == "resume":
                return prefix + self._request(state, Role(role))
            if action == "prepare" and draft.status == "offered":
                return prefix + self._prepare(state, draft)
        clear_pending(state)
        if state.editing:
            role, key = state.editing
            draft = state.drafts.get(role)
            if len(text) > 400:
                return prefix + [Reply("Для одного поля используйте до 400 символов или /back.")]
            # Unambiguous typed values need no model. Other text is classified before assignment.
            typed_value = bool(
                key in DATE_FIELDS
                and re.fullmatch(r"[\d./:\-\sв]+", text)
                or key == "budget"
                and re.fullmatch(
                    r"(?:до\s+|от\s+)?\d[\d\s.,]*(?:млн|тыс\.?|рублей|руб\.?|₽)?(?:\s+рублей)?",
                    text,
                    re.IGNORECASE,
                )
            )
            decision = None if typed_value else await self.llm.classify_edit(text, role, key)
            if decision and decision.action == "clarify":
                return prefix + [Reply(clarification(decision.clarification))]
            if decision and decision.action == "question":
                state.paused_edits[role] = key
                state.editing = None
            else:
                if issue := field_issue(key, text):
                    return prefix + [self._ask_field(state, draft, key, issue)]
                draft.fields[key] = text
                draft.touch()
                state.editing = None
                state.paused_edits.pop(role, None)
                if state.editing_prepare:
                    return prefix + self._prepare(state, draft)
                return prefix + self._request(state, Role(role))

        plan = await self.llm.route(text, state)
        if not plan.routes:
            return prefix + [Reply(clarification(plan.clarification))]
        if len({r.role for r in plan.routes}) != len(plan.routes):
            raise LLMError("Не удалось однозначно определить темы. Уточните ваш вопрос.")
        old_role = state.active
        clear_pending(state)
        resume_roles = []
        issues = []
        for route in plan.routes:
            if not route.query.strip() or len(route.query) > self.max_chars:
                raise LLMError("Не удалось разобрать вопрос. Попробуйте переформулировать.")
            draft = state.drafts.get(route.role)
            if draft and route.resume and draft.status in ACTIVE_STATUSES:
                resume_roles.append(route.role)
            updates = {
                u.key: u.value.strip()
                for u in route.updates
                if u.key in FIELDS[route.role]
                and u.value.strip()
                and len(u.value) <= 400
                and u.value.strip() in text
            }
            if route.role == Role.HR and "schedule" in updates:
                value = updates["schedule"]
                if not explicit_readiness(value):
                    updates.pop("schedule")
                    if is_question(value):
                        updates["questions"] = value
            for key, value in list(updates.items()):
                if issue := field_issue(key, value):
                    issues.append((route.role, key, issue))
                    updates.pop(key)
            if route.role == Role.HR and "license" in updates:
                vacancy = updates.get("vacancy", (draft.fields.get("vacancy", "") if draft else ""))
                if "H01" not in vacancy.upper() and "продаж" not in vacancy.lower():
                    updates.pop("license")
            if updates or any(role == route.role for role, _, _ in issues):
                if not draft or draft.status not in ACTIVE_STATUSES:
                    if draft:
                        state.archive.append(asdict(draft))
                    draft = Draft(route.role)
                    state.drafts[route.role] = draft
                if any(draft.fields.get(k) != v for k, v in updates.items()):
                    draft.fields.update(updates)
                    draft.status = "collecting"
                    draft.touch()
        answers = await asyncio.gather(
            *(
                self.llm.answer(r.role, redact(r.query), state)
                if not any(role == r.role for role, _, _ in issues)
                else asyncio.sleep(0, result="")
                for r in plan.routes
            )
        )
        replies = prefix[:]
        for route, answer in zip(plan.routes, answers):
            answer = redact(answer)
            heading = f"{LABELS[route.role]}\n\n" if len(plan.routes) > 1 else ""
            if answer:
                replies.append(Reply(heading + answer))
            history = state.histories.setdefault(route.role, [])
            history.extend(
                [
                    {"role": "user", "content": redact(route.query)},
                    {"role": "assistant", "content": answer},
                ]
            )
            state.histories[route.role] = history[-16:]
            draft = state.drafts.get(route.role)
            if any(role == route.role for role, _, _ in issues):
                continue
            if draft and route.role in state.paused_edits:
                replies.append(self._edit_offer(draft))
            elif route.role in resume_roles:
                if len(plan.routes) == 1:
                    expect(state, "resume", draft)
                replies.append(
                    Reply(
                        f"{LABELS[route.role]}: продолжить сохранённый черновик?",
                        [
                            [action_button("resume", draft, "Продолжить черновик")],
                        ],
                    )
                )
            elif route.offer_summary and draft and draft.fields and draft.status in ACTIVE_STATUSES:
                # Application asks for consent; model cannot prepare/finish a request.
                replies.append(offer(draft))
                if len(plan.routes) == 1:
                    expect(state, "prepare", draft)
            elif old_role != route.role and draft and draft.status in ACTIVE_STATUSES:
                replies.append(
                    Reply(
                        f"В отделе «{LABELS[route.role]}» сохранён черновик. Открыть его можно через /request."
                    )
                )
        state.active = plan.routes[-1].role
        if issues:
            role, key, issue = issues[0]
            state.active = role
            state.editing_prepare = False
            replies.append(self._ask_field(state, state.drafts[role], key, issue))
        state.recent = (
            state.recent + [{"role": r.role, "query": redact(r.query)} for r in plan.routes]
        )[-8:]
        return replies

    def _callback(self, state: Session, data: str) -> list[Reply]:
        parts = data.split(":")
        if len(parts) not in {4, 5} or parts[0] != "d":
            return [Reply("Неизвестная кнопка. Откройте черновик через /request.")]
        _, action, role, token, *extra = parts
        draft = state.drafts.get(role)
        if not draft or draft.token != token or draft.status not in ACTIVE_STATUSES:
            return [
                Reply(
                    "Эта кнопка устарела. Откройте актуальный черновик через выбор отдела и /request."
                )
            ]
        if action == "prepare" and draft.status != "offered":
            return [Reply("Сначала подтвердите подготовку через /request.")]
        if action in {"edit", "finish", "field"} and draft.status not in {"prepared", "editing"}:
            return [Reply("Сначала подготовьте сводку через /request.")]
        state.active, state.editing = role, None
        clear_pending(state)
        if action == "cancel":
            state.paused_edits.pop(role, None)
            draft.status = "cancelled"
            draft.touch()
            return [
                Reply("Черновик отменён. Можно продолжить разговор. Отправки сотрудникам не было.")
            ]
        if action == "finish":
            state.paused_edits.pop(role, None)
            draft.status = "completed"
            draft.touch()
            return [
                Reply(
                    "Работа с учебной сводкой завершена. Отправка и регистрация обращения не выполнялись."
                )
            ]
        if action == "resume":
            return self._request(state, Role(role))
        if action == "resume_edit" and role in state.paused_edits:
            key = state.paused_edits.pop(role)
            state.editing_prepare = True
            return [self._ask_field(state, draft, key, "Введите новое значение поля.")]
        if action == "prepare":
            return self._prepare(state, draft)
        if action == "edit":
            draft.status = "editing"
            draft.touch()
            buttons = [
                [Button(label, f"d:field:{role}:{draft.token}:{index}")]
                for index, (key, label) in enumerate(FIELDS[Role(role)].items())
                if key in relevant_fields(draft)
            ]
            return [Reply("Какое поле изменить? Для возврата используйте /back.", buttons)]
        if action == "field" and len(extra) == 1 and re.fullmatch(r"\d{1,2}", extra[0]):
            index = int(extra[0])
            keys = list(FIELDS[Role(role)])
            if index < len(keys) and keys[index] in relevant_fields(draft):
                key = keys[index]
                state.editing = [role, key]
                state.editing_prepare = True
                return [
                    Reply(
                        f"Введите новое значение «{FIELDS[Role(role)][key]}» (до 400 символов). /back отменяет редактирование."
                    )
                ]
        return [Reply("Неизвестная кнопка. Откройте черновик через /request.")]
