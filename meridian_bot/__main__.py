import argparse
import asyncio
import logging
import sys

from aiogram import Bot
from aiogram.utils.token import validate_token

from .config import ROOT, Settings
from .llm import Knowledge, OpenAIGateway
from .service import BotService
from .storage import Store
from .telegram import create_router, polling


async def run(settings: Settings, knowledge: Knowledge):
    validate_token(settings.telegram_token)
    store = Store(settings.db_path)
    gateway = OpenAIGateway(settings.openai_key, settings.model, settings.timeout, knowledge)
    try:
        async with Bot(settings.telegram_token) as bot:
            service = BotService(store, gateway, settings.max_message_chars)
            logging.getLogger(__name__).info("Запуск локального polling. Остановка: Ctrl+C.")
            await polling(bot, create_router(service, settings))
    finally:
        await gateway.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Учебный Telegram-бот Меридиан Драйв")
    parser.add_argument("--check", action="store_true", help="Проверка файлов без сетевых запросов")
    args = parser.parse_args()
    # SDK/http libraries can log request URLs or exception details; do not enable them.
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger(__name__).setLevel(logging.INFO)
    try:
        settings = Settings.load(require_keys=not args.check)
        knowledge = Knowledge(ROOT / "gpts-import-kit")
        if args.check:
            print("Материалы трёх ролей доступны. Модель: " + settings.model)
            print("TELEGRAM_BOT_TOKEN: " + ("задан" if settings.telegram_token else "не задан"))
            print("OPENAI_API_KEY: " + ("задан" if settings.openai_key else "не задан"))
            print("Сетевые запросы не выполнялись; действительность ключей не проверялась.")
            return 0
        asyncio.run(run(settings, knowledge))
        return 0
    except KeyboardInterrupt:
        print("Бот остановлен.")
        return 0
    except ValueError:
        print(
            "Проверьте .env и материалы трёх отделов. Значения секретов не выводятся.",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        print(
            f"Не удалось запустить бот ({type(exc).__name__}). Проверьте сеть, токены, "
            "отсутствие webhook и другого запущенного экземпляра. Секреты не выводятся.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
