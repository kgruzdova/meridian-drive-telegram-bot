from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class Role(StrEnum):
    SALES = "sales"
    HR = "hr"
    SERVICE = "service"


LABELS = {Role.SALES: "Продажи", Role.HR: "HR", Role.SERVICE: "Сервис"}
ROLE_BUTTONS = {"Подобрать автомобиль": Role.SALES, "Вакансии": Role.HR, "Сервис": Role.SERVICE}
FIELDS = {
    Role.SALES: {
        "goal": "Цель обращения",
        "car": "Модель или ID автомобиля",
        "budget": "Бюджет",
        "condition": "Новый или с пробегом",
        "requirements": "Важные требования",
        "trade_in": "Сведения о trade-in",
        "visit": "Желаемые дата и время визита",
        "questions": "Вопросы менеджеру",
    },
    Role.HR: {
        "vacancy": "Вакансия или ID",
        "experience": "Релевантный опыт",
        "skills": "Навыки",
        "schedule": "Готовность к графику и формату",
        "license": "Категория B",
        "interview": "Желаемое время интервью",
        "questions": "Вопросы HR",
    },
    Role.SERVICE: {
        "category": "Тип обращения",
        "car": "Модель и год",
        "mileage": "Пробег",
        "handover": "Дата передачи автомобиля",
        "symptoms": "Услуга или симптомы",
        "complaint": "Что произошло и ожидаемое решение",
        "visit": "Желаемые дата и время",
        "questions": "Вопросы специалисту",
    },
}
DISCLAIMER = (
    "Учебная сводка подготовлена. Отправка сотрудникам и регистрация обращения "
    "не выполнялись. Запись не подтверждена."
)
WELCOME = (
    "Здравствуйте! Я учебный помощник «Меридиан Драйв». Помогу подобрать автомобиль, "
    "узнать о вакансиях или обслуживании. Все данные в этой демонстрации вымышленные. "
    "Что вас интересует?"
)


def new_token() -> str:
    return uuid4().hex[:12]


@dataclass
class Draft:
    role: str
    fields: dict[str, str] = field(default_factory=dict)
    status: str = "collecting"
    token: str = field(default_factory=new_token)

    def touch(self) -> None:
        self.token = new_token()


@dataclass
class Session:
    active: str | None = None
    drafts: dict[str, Draft] = field(default_factory=dict)
    archive: list[dict] = field(default_factory=list)
    histories: dict[str, list[dict]] = field(default_factory=dict)
    recent: list[dict] = field(default_factory=list)
    pending: str | None = None
    pending_action: str | None = None
    pending_token: str | None = None
    editing: list[str] | None = None
    editing_prepare: bool = True
    paused_edits: dict[str, str] = field(default_factory=dict)
    welcomed: bool = False
    seen_events: list[str] = field(default_factory=list)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FieldUpdate(StrictModel):
    key: str
    value: str


class Route(StrictModel):
    role: Role
    query: str
    updates: list[FieldUpdate] = Field(max_length=9)
    offer_summary: bool
    resume: bool


class RoutePlan(StrictModel):
    routes: list[Route] = Field(max_length=3)
    clarification: str | None


class Answer(StrictModel):
    text: str


class EditDecision(StrictModel):
    action: Literal["value", "question", "clarify"]
    clarification: str | None


@dataclass
class Button:
    text: str
    data: str


@dataclass
class Reply:
    text: str
    buttons: list[list[Button]] = field(default_factory=list)
