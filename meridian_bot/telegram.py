import logging
from collections.abc import Awaitable, Callable

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command
from aiogram.types import (
    BotCommand,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
)

from .config import Settings
from .domain import ROLE_BUTTONS, Reply
from .service import BotService

logger = logging.getLogger(__name__)


def menu() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text=x)] for x in ROLE_BUTTONS],
        resize_keyboard=True,
        input_field_placeholder="Задайте вопрос или выберите отдел",
    )


def chunks(text: str, max_units: int = 3500) -> list[str]:
    """Keep below Telegram's limit, including surrogate pairs and long unbroken text."""
    result, buffer, units = [], [], 0
    for char in text:
        size = 2 if ord(char) > 0xFFFF else 1
        if units + size > max_units:
            result.append("".join(buffer))
            buffer, units = [], 0
        buffer.append(char)
        units += size
    if buffer:
        result.append("".join(buffer))
    return result or ["Не удалось сформировать ответ."]


async def send_replies(message: Message, replies: list[Reply]) -> None:
    for reply in replies:
        parts = chunks(reply.text)
        for index, text in enumerate(parts):
            keyboard = menu()
            if index == len(parts) - 1 and reply.buttons:
                keyboard = InlineKeyboardMarkup(
                    inline_keyboard=[
                        [InlineKeyboardButton(text=b.text, callback_data=b.data) for b in row]
                        for row in reply.buttons
                    ]
                )
            # No Markdown/HTML parse mode: user/model content is plain text.
            await message.answer(text, reply_markup=keyboard)


def create_router(service: BotService, settings: Settings) -> Router:
    router = Router(name="meridian")

    def allowed(user_id: int | None) -> bool:
        return user_id is not None and (
            not settings.allowed_users or user_id in settings.allowed_users
        )

    async def run_safely(message: Message, operation: Callable[[], Awaitable[list[Reply]]]):
        try:
            replies = await operation()
            await send_replies(message, replies)
        except Exception as exc:
            # Do not log exception text, request payloads, names, IDs or credentials.
            logger.error("Обработка не завершена: %s", type(exc).__name__)
            await message.answer(
                "Не удалось завершить обработку. Если сводка уже готовилась, "
                "откройте её через /request. Иначе повторите вопрос позже."
            )

    @router.message(Command("start", "help", "request", "cancel", "back"))
    @router.message(F.text)
    async def text_message(message: Message):
        if message.chat.type != "private":
            return
        if not allowed(message.from_user.id if message.from_user else None):
            await message.answer("Этот учебный бот доступен только участникам тестирования.")
            return
        await run_safely(
            message,
            lambda: service.dispatch(
                message.chat.id, "text", message.text or "", f"m:{message.message_id}"
            ),
        )

    @router.callback_query()
    async def callback(query: CallbackQuery):
        # Acknowledge immediately so slow API/storage work does not leave a spinner.
        await query.answer()
        message = query.message
        if not isinstance(message, Message) or message.chat.type != "private":
            return
        if not allowed(query.from_user.id):
            return
        await run_safely(
            message,
            lambda: service.dispatch(
                message.chat.id, "callback", query.data or "", f"c:{query.id}"
            ),
        )

    @router.message()
    async def unsupported(message: Message):
        if message.chat.type == "private" and allowed(
            message.from_user.id if message.from_user else None
        ):
            await message.answer(
                "Пока поддерживается только текст. Не отправляйте реальные контакты и документы. "
                "Опишите вопрос словами или выберите отдел.",
                reply_markup=menu(),
            )

    return router


async def polling(bot: Bot, router: Router) -> None:
    webhook = await bot.get_webhook_info()
    if webhook.url:
        raise RuntimeError(
            "У бота настроен webhook. Не изменяю его автоматически. "
            "Для этой локальной версии используйте отдельного учебного бота без webhook."
        )
    await bot.set_my_commands(
        [
            BotCommand(command="start", description="Начало и выбор отдела"),
            BotCommand(command="help", description="Как работает учебный бот"),
            BotCommand(command="request", description="Текущий черновик и сводка"),
            BotCommand(command="cancel", description="Отменить текущий черновик"),
            BotCommand(command="back", description="Выйти из редактирования поля"),
        ]
    )
    dispatcher = Dispatcher()
    dispatcher.include_router(router)
    await dispatcher.start_polling(bot, allowed_updates=dispatcher.resolve_used_update_types())
