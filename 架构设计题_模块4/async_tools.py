"""模块四 4.1。运行 python async_tools.py 即可离线演示。"""
import json
import sqlite3
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from uuid import uuid4

from agent import Tool, demo_model, final, search, tool_call
from sessions import Sessions


def init_jobs(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            task_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, window_id TEXT NOT NULL,
            city TEXT NOT NULL, status TEXT NOT NULL, result TEXT,
            acknowledged INTEGER NOT NULL DEFAULT 0
        )
    """)


def offline_model(messages, tools):
    last = messages[-1]
    if last["role"] == "user":
        question = last["content"]
        if question.startswith("生成天气报告 "):
            return tool_call("weather_report", city=question.split()[-1])
        if question.startswith("查询任务 "):
            return tool_call("get_task", task_id=question.split()[-1])
    if last["role"] == "tool":
        name = json.loads(messages[-2]["content"])["name"]
        result = json.loads(last["content"])
        if not result["ok"]:
            return final(result["error"])
        if name == "weather_report":
            return final(f"报告已受理，任务编号 {result['value']['task_id']}，完成后通知你。")
        if name == "get_task":
            task = result["value"]
            return final(task["result"] or task["status"])
    return demo_model(messages, tools)


def ask(sessions, user, window, question, model=offline_model, *, trace=None):
    key = (user.strip(), window.strip())
    pending = {}

    def submit(city):
        if city not in ("广州", "北京"):
            raise ValueError("仅支持广州或北京")
        # 同一轮内重复请求同一城市，复用任务编号。
        if city not in pending:
            pending[city] = uuid4().hex
        return {"status": "accepted", "task_id": pending[city]}

    def lookup(task_id):
        if not isinstance(task_id, str):
            raise ValueError("任务编号必须为字符串")
        if task_id in pending.values():
            return {"status": "accepted", "result": None}
        row = sessions.db.execute("""
            SELECT status, result FROM jobs WHERE user_id=? AND window_id=? AND task_id=?
        """, (*key, task_id)).fetchone()
        if row is None:
            raise ValueError("未找到该任务")
        return {"status": row[0], "result": row[1]}

    def save(db):
        db.executemany("""
            INSERT INTO jobs(task_id,user_id,window_id,city,status) VALUES (?,?,?,?,'queued')
        """, [(task_id, *key, city) for city, task_id in pending.items()])

    report = Tool("weather_report", "后台生成模拟天气报告。仅返回受理回执，请告知编号并结束本轮。", {
        "type": "object", "properties": {"city": {"enum": ["广州", "北京"]}},
        "required": ["city"], "additionalProperties": False,
    }, submit)
    query = Tool("get_task", "按任务编号查状态和最终结果", {
        "type": "object", "properties": {"task_id": {"type": "string"}},
        "required": ["task_id"], "additionalProperties": False,
    }, lookup)
    return sessions.ask(*key, question, model, extra_tools=(report, query),
                        on_save=save, trace=trace)


def make_report(city):
    time.sleep(2)  # 模拟耗时 I/O，复用原有离线搜索数据。
    data = search(city + "明天天气")
    tip = "出门记得带伞。" if data["rain"] else "适合户外活动。"
    return f"模拟报告｜{data['text']}，{tip}"


def work_once(path, execute=make_report):
    """每个 Worker 独立连接。条件更新保证同一任务只有一个领取者。"""
    with closing(sqlite3.connect(path)) as db:
        with db:
            row = db.execute("""
                UPDATE jobs SET status='running'
                WHERE rowid=(SELECT rowid FROM jobs WHERE status='queued' ORDER BY rowid LIMIT 1)
                AND status='queued' RETURNING task_id, city
            """).fetchone()
        if not row:
            return False
        task_id, city = row
        # 慢操作期间不持有写锁，也不触碰会话历史。
        try:
            result = execute(city)
            status = "succeeded"
        except Exception:
            status, result = "failed", f"{city}报告生成失败，请稍后重试。"
        with db:
            db.execute("""
                UPDATE jobs SET status=?, result=? WHERE task_id=? AND status='running'
            """, (status, result, task_id))
        return True


def deliver(db, user, window, send):
    """终态行兼作收件箱。发送失败保留未读，接收端可用 task_id 去重。"""
    key = (user.strip(), window.strip())
    rows = db.execute("""
        SELECT task_id, status, result FROM jobs WHERE user_id=? AND window_id=?
        AND status IN ('succeeded','failed') AND acknowledged=0 ORDER BY rowid
    """, key).fetchall()
    for task_id, status, result in rows:
        send(task_id, status, result)
        with db:
            db.execute("""
                UPDATE jobs SET acknowledged=1 WHERE task_id=? AND user_id=? AND window_id=?
            """, (task_id, *key))
    return len(rows)


def serve(path, stop):
    while not stop.is_set():
        if not work_once(path):
            stop.wait(0.05)


def main():
    start = time.monotonic()

    def show(text):
        print(f"[{time.monotonic()-start:.2f}s] {text}", flush=True)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "demo.sqlite3"
        with closing(Sessions(path)) as sessions, ThreadPoolExecutor(1) as pool:
            init_jobs(sessions.db)
            events = []

            def chat(question):
                show("用户  " + question)
                show("Agent " + ask(sessions, "A", "1", question, trace=events.append))

            def notify(tid, state, text):
                show(f"通知  {tid} {state} {text}")

            stop = Event()
            worker = pool.submit(serve, path, stop)
            try:
                chat("生成天气报告 广州")
                task_id = events[0]["result"]["value"]["task_id"]
                chat("7 × 6")
                # 脚本在此等待展示通知，ask 本身不等待后台结果。
                while not deliver(sessions.db, "A", "1", notify):
                    if worker.done():
                        worker.result()
                    time.sleep(0.05)
                chat("再加 10")
                chat("查询任务 " + task_id)
            finally:
                stop.set()
                worker.result()


if __name__ == "__main__":
    main()
