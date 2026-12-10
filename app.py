"""Терминальный чат. Каждая реплика продолжает один диалог LangGraph."""

import os
from contextlib import closing
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, ToolMessage
from qdrant_client import QdrantClient

from agent import build_agent
from indexer import DATA, collection_name, embeddings
from tools import make_tools


def main():
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        print("Добавь OPENAI_API_KEY в .env. Пример полей находится в .env.example.")
        return 1
    if not (DATA / "db").exists():
        print("Индекс ещё не создан. Сначала запусти indexer.py.")
        return 1

    encoder = embeddings()
    collection = collection_name(encoder)
    with closing(QdrantClient(path=str(DATA / "db"))) as db:
        if not db.collection_exists(collection) or not db.count(collection, exact=True).count:
            print("В Qdrant нет фильмов для выбранной модели эмбеддингов. Запусти indexer.py.")
            return 1

        agent = build_agent(make_tools(db, collection, encoder))
        # Один thread_id объединяет реплики и ответы инструментов до выхода из чата.
        config = {"configurable": {"thread_id": str(uuid4())}, "recursion_limit": 20}
        print("Find My Movie. Введи /exit, чтобы выйти.")
        while True:
            try:
                query = input("\nТы: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if query == "/exit":
                break
            if not query:
                continue
            previous = agent.get_state(config)
            before = len(previous.values.get("messages", []))
            try:
                state = agent.invoke({"messages": [HumanMessage(content=query)]}, config)
            except Exception as error:
                print(f"Ошибка запроса ({type(error).__name__}). Проверь ключ, модель и сеть.")
                # Откатываемся к предыдущему checkpoint. При первом сбое начинаем пустой диалог.
                config = previous.config if previous.values else {
                    **config, "configurable": {"thread_id": str(uuid4())},
                }
                continue
            config = {**config, "configurable": {"thread_id": config["configurable"]["thread_id"]}}
            used = [message.name for message in state["messages"][before:]
                    if isinstance(message, ToolMessage)]
            print(f"[{state['branch']}{' / ' + ', '.join(used) if used else ''}]")
            print("Агент:", state["messages"][-1].text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
