import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from agent import final, tool_call
from async_tools import ask, deliver, init_jobs, work_once
from sessions import Sessions


class AsyncTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "test.sqlite3"
        self.sessions = Sessions(self.path)
        self.addCleanup(self.sessions.close)
        self.db = self.sessions.db
        init_jobs(self.db)
        self.sent = []

    def submit(self):
        events = []
        answer = ask(self.sessions, "A", "1", "生成天气报告 广州", trace=events.append)
        tid = events[0]["result"]["value"]["task_id"]
        self.assertIn(tid, answer)
        return tid

    def push(self, user="A", window="1"):
        return deliver(self.db, user, window, lambda *args: self.sent.append(args))

    def test_chat_during_work(self):
        entered, release = Event(), Event()

        def slow(city):
            entered.set()
            if not release.wait(5):
                raise TimeoutError()
            return city + "有雨"

        tid = self.submit()
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(work_once, self.path, slow)
            try:
                self.assertTrue(entered.wait(3))
                self.assertEqual(ask(self.sessions, "A", "1", "查询任务 " + tid), "running")
                self.assertEqual(ask(self.sessions, "A", "1", "7 × 6"), "结果是 42。")
                self.assertFalse(work_once(self.path))
                self.assertEqual(self.push(), 0)
            finally:
                release.set()
            self.assertTrue(job.result())
        self.assertEqual(self.push(), 1)
        self.assertEqual(self.sent, [(tid, "succeeded", "广州有雨")])
        self.assertEqual(ask(self.sessions, "A", "1", "再加 10"), "结果是 52。")

    def test_isolation(self):
        tid = self.submit()
        work_once(self.path, lambda city: "结果")
        for user, window in [("B", "1"), ("A", "2")]:
            self.assertEqual(self.push(user, window), 0)
            self.assertEqual(ask(self.sessions, user, window, "查询任务 " + tid), "未找到该任务")
        self.assertEqual(self.push(), 1)

    def test_disconnect_and_reopen(self):
        tid = self.submit()
        work_once(self.path, lambda city: "有雨")

        def disconnected(*args):
            raise ConnectionError()

        with self.assertRaises(ConnectionError):
            deliver(self.db, "A", "1", disconnected)
        self.sessions.close()
        reopened = Sessions(self.path)
        self.addCleanup(reopened.close)
        self.db = reopened.db
        self.assertEqual(self.push(), 1)
        self.assertEqual(self.push(), 0)
        self.assertEqual(ask(reopened, "A", "1", "查询任务 " + tid), "有雨")

    def test_failure(self):
        tid = self.submit()
        work_once(self.path, lambda city: 1 / 0)
        self.assertEqual(self.push(), 1)
        self.assertEqual(self.sent[0][:2], (tid, "failed"))
        self.assertIn("失败", self.sent[0][2])

    def test_rollback(self):
        self.db.execute("""CREATE TRIGGER reject BEFORE INSERT ON jobs
                           BEGIN SELECT RAISE(ABORT,'full'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.submit()
        self.assertIsNone(self.db.execute("SELECT * FROM sessions").fetchone())
        self.assertFalse(work_once(self.path))

    def test_duplicate_in_one_turn(self):
        call = tool_call("weather_report", city="广州")
        replies = iter([call, call, final("已受理")])
        events = []
        ask(self.sessions, "A", "1", "报告", lambda *_: next(replies), trace=events.append)
        self.assertEqual(events[0]["result"], events[1]["result"])
        self.assertEqual(self.db.execute("SELECT count(*) FROM jobs").fetchone()[0], 1)
