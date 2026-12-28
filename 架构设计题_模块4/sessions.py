"""按用户和窗口保存会话。直接运行此文件进入交互模式。"""
import argparse
import json
import sqlite3
from collections.abc import Callable
from contextlib import closing

from agent import Model, TodoStore, Tool, Trace, build_registry, demo_model, real_model, run_agent


def compact(history, budget):
    """只保留预算内最新的完整问答对，避免留下孤立回答。"""
    start = len(history)
    while start >= 2:
        cost = sum(len(m["content"]) for m in history[start - 2:start])
        if cost > budget:
            break
        budget -= cost
        start -= 2
    return history[start:]


class Sessions:
    def __init__(self, path=":memory:", *, history_chars=4000):
        self.history_chars = history_chars
        self.db = sqlite3.connect(path)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                user_id TEXT, window_id TEXT, state TEXT NOT NULL, version INTEGER NOT NULL,
                PRIMARY KEY(user_id, window_id)
            )
        """)

    def close(self):
        self.db.close()

    def ask(self, user_id: str, window_id: str, question: str, model: Model = demo_model,
            *, trace: Trace | None = None, max_steps=5,
            extra_tools: tuple[Tool, ...] = (),
            on_save: Callable[[sqlite3.Connection], None] | None = None) -> str:
        key = (user_id.strip(), window_id.strip())
        question = question.strip()
        if not all(key) or not question:
            raise ValueError("用户、窗口和问题均不能为空")
        row = self.db.execute(
            "SELECT state, version FROM sessions WHERE user_id=? AND window_id=?", key
        ).fetchone()
        store = TodoStore()
        history, version = [], 0
        if row:
            state = json.loads(row[0])
            version = row[1]
            store.todos = dict(state["todos"])
            store.next_id = state["next_id"]
            history = compact(state["history"], self.history_chars)

        tools = build_registry(store)
        tools.update({tool.name: tool for tool in extra_tools})
        answer = run_agent(question, model, tools, history=history,
                           max_steps=max_steps, trace=trace)
        history.extend([{"role": "user", "content": question},
                        {"role": "assistant", "content": answer}])
        state = json.dumps({"history": compact(history, self.history_chars),
                            "todos": list(store.todos.items()), "next_id": store.next_id},
                           ensure_ascii=False)
        # 模型请求期间不持有数据库写锁。同一窗口并发写入时拒绝覆盖新版本。
        with self.db:
            saved = self.db.execute("""
                INSERT INTO sessions VALUES (?, ?, ?, 1)
                ON CONFLICT(user_id, window_id) DO UPDATE
                SET state=excluded.state, version=sessions.version+1
                WHERE sessions.version=?
            """, (*key, state, version))
            if saved.rowcount != 1:
                raise RuntimeError("该窗口已在别处更新，本轮未保存，请重试。")
            if on_save is not None:
                on_save(self.db)  # 与窗口快照一起提交或回滚。
        return answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="A")
    parser.add_argument("--window", default="1")
    parser.add_argument("--db", default="sessions.sqlite3")
    parser.add_argument("--live", action="store_true", help="调用真实模型，可能产生费用")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    model = real_model if args.live else demo_model
    window = args.window
    print("输入 /switch 2 切换窗口，/quit 退出。")
    with closing(Sessions(args.db)) as sessions:
        while True:
            try:
                question = input(f"[{args.user}/{window}] > ").strip()
                if question == "/quit":
                    break
                if question.startswith("/switch "):
                    window = question.split(maxsplit=1)[1]
                    continue
                print(sessions.ask(args.user, window, question, model,
                                   trace=print if args.trace else None))
            except (KeyboardInterrupt, EOFError):
                break
            except (RuntimeError, ValueError, sqlite3.Error) as error:
                print(f"本轮未保存：{error}")


if __name__ == "__main__":
    main()
