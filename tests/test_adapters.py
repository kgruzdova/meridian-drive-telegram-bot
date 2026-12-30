import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.methods import AnswerCallbackQuery, SendMessage
from aiogram.types import Message, Update
from openai import AsyncOpenAI

from meridian_bot.config import ROOT, Settings
from meridian_bot.domain import Answer, Role, Session
from meridian_bot.llm import Knowledge, LLMError, OpenAIGateway
from meridian_bot.service import BotService
from meridian_bot.storage import Store
from meridian_bot.telegram import chunks, create_router


def test_knowledge_loads_all_roles():
    knowledge = Knowledge(ROOT / "gpts-import-kit")
    assert "2 890 000" in knowledge.facts[Role.SALES]
    assert "H03" in knowledge.facts[Role.HR]
    assert "18 900" in knowledge.facts[Role.SERVICE]
    assert "виртуальный помощник" in knowledge.instructions[Role.HR]


def test_knowledge_fails_closed(tmp_path):
    with pytest.raises(ValueError, match="Недоступны материалы"):
        Knowledge(tmp_path)


def test_telegram_chunks_handles_emoji():
    text = "🚗" * 5000 + "текст" * 2000
    parts = chunks(text)
    assert "".join(parts) == text
    assert all(len(p.encode("utf-16-le")) // 2 <= 3500 for p in parts)


async def test_real_sdk_serialization_with_mock_http():
    captured = []

    def respond(request):
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "gpt-6-luna",
                "error": None,
                "output": [
                    {
                        "id": "msg_test",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps({"text": "Учебный ответ"}, ensure_ascii=False),
                                "annotations": [],
                            }
                        ],
                    }
                ],
            },
        )

    gateway = OpenAIGateway(
        "test-placeholder", "gpt-6-luna", 5, Knowledge(ROOT / "gpts-import-kit")
    )
    await gateway.client.close()
    gateway.client = AsyncOpenAI(
        api_key="test-placeholder",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    try:
        result = await gateway.answer(Role.SERVICE, "Цена ТО?", Session())
    finally:
        await gateway.close()
    assert result == "Учебный ответ"
    payload = captured[0]
    assert payload["model"] == "gpt-6-luna"
    assert payload["store"] is False
    assert payload["reasoning"] == {"effort": "none"}
    assert payload["text"]["format"]["type"] == "json_schema"
    assert "tools" not in payload


@pytest.mark.parametrize(
    "result",
    [
        SimpleNamespace(status="incomplete", output_parsed=None),
        SimpleNamespace(status="completed", output_parsed=None),
    ],
)
async def test_incomplete_or_refused_responses_are_safe(result):
    gateway = OpenAIGateway(
        "test-placeholder", "gpt-6-luna", 5, Knowledge(ROOT / "gpts-import-kit")
    )
    gateway.client.responses.parse = AsyncMock(return_value=result)
    try:
        with pytest.raises(LLMError):
            await gateway._parse("system", {}, Answer, 100)
    finally:
        await gateway.close()


async def test_error_text_does_not_leak_to_user():
    gateway = OpenAIGateway(
        "test-placeholder", "gpt-6-luna", 5, Knowledge(ROOT / "gpts-import-kit")
    )
    gateway.client.responses.parse = AsyncMock(side_effect=RuntimeError("secret-must-not-escape"))
    try:
        with pytest.raises(LLMError) as error:
            await gateway._parse("system", {}, Answer, 100)
        assert "secret" not in str(error.value)
    finally:
        await gateway.close()


class CaptureSession(BaseSession):
    def __init__(self):
        super().__init__()
        self.sent = []

    async def close(self):
        pass

    async def make_request(self, bot, method, timeout=None):
        self.sent.append(method)
        if isinstance(method, SendMessage):
            return Message(
                message_id=99,
                date=datetime.now(timezone.utc),
                chat={"id": method.chat_id, "type": "private"},
                text=method.text,
            )
        if isinstance(method, AnswerCallbackQuery):
            return True
        raise AssertionError(type(method))

    async def stream_content(self, *args, **kwargs):
        yield b""


async def test_aiogram_update_to_private_reply_and_access_control(tmp_path):
    transport = CaptureSession()
    bot = Bot("000000:TEST_ONLY_NOT_A_REAL_TOKEN", session=transport)
    settings = Settings("", "", allowed_users=frozenset({10}))
    service = BotService(Store(tmp_path / "db.sqlite"), SimpleNamespace())
    dispatcher = Dispatcher()
    dispatcher.include_router(create_router(service, settings))
    try:
        for user_id in [10, 11]:
            update = Update.model_validate(
                {
                    "update_id": user_id,
                    "message": {
                        "message_id": user_id,
                        "date": 1,
                        "chat": {"id": user_id, "type": "private"},
                        "from": {"id": user_id, "is_bot": False, "first_name": "Тест"},
                        "text": "/start",
                    },
                }
            )
            await dispatcher.feed_update(bot, update)
        assert "учебный помощник" in transport.sent[0].text
        assert transport.sent[0].reply_markup.keyboard[0][0].text == "Подобрать автомобиль"
        assert "участникам тестирования" in transport.sent[-1].text
    finally:
        await bot.session.close()
