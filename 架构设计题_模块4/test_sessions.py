import tempfile
import unittest
from pathlib import Path

import agent
from sessions import Sessions


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.sessions = Sessions()
        self.addCleanup(self.sessions.close)

    def ask(self, question, window="1", user="A", **options):
        return self.sessions.ask(user, window, question, **options)

    def test_window_and_user_isolation(self):
        self.ask("查一下广州明天天气，如果下雨提醒我带伞")
        self.ask("帮我记录写周报", "2")
        self.assertEqual(self.ask("查看待办"), "#1 明天带伞")
        self.assertEqual(self.ask("查看待办", "2"), "#1 写周报")
        self.assertEqual(self.ask("查看待办", user="B"), "暂无待办。")

    def test_conversation(self):
        self.ask("我叫小明")
        self.ask("我叫小王", "2")
        self.assertEqual(self.ask("我叫什么？"), "你叫小明。")
        self.assertEqual(self.ask("我叫什么"), "你叫小明。")
        self.assertEqual(self.ask("我叫什么", "2"), "你叫小王。")
        self.assertIn("没有", self.ask("我叫什么", user="B"))

    def test_tool_followup(self):
        events = []
        self.ask("7 × 6")
        self.ask("1 + 1", "2")
        self.assertEqual(self.ask("再加10", trace=events.append), "结果是 52。")
        self.assertEqual(events[0]["arguments"]["a"], 42)
        self.ask("广州明天天气")
        self.assertIn("北京明天晴", self.ask("那北京呢？"))

    def test_resume(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            path = Path(folder) / "sessions.sqlite3"
            first = Sessions(path)
            try:
                first.ask("A", "1", "帮我记录读书")
                first.ask("A", "1", "我叫小王")
            finally:
                first.close()
            second = Sessions(path)
            try:
                self.assertIn("小王", second.ask("A", "1", "我叫什么"))
                self.assertIn("#2", second.ask("A", "1", "帮我记录跑步"))
                self.assertIn("#1：读书", second.ask("A", "1", "删除第一条待办"))
                self.assertEqual(second.ask("A", "1", "查看待办"), "#2 跑步")
            finally:
                second.close()

    def test_compaction(self):
        self.sessions.history_chars = 6
        self.ask("帮我记录读书")
        self.ask("我叫小明")
        self.ask("你好")

        def inspect(messages, tools):
            self.assertEqual([m["content"] for m in messages], ["你好", "你好！", "测试"])
            return agent.final("通过")

        self.ask("测试", model=inspect)
        self.assertEqual(self.ask("查看待办"), "#1 读书")

    def test_decision_and_unknown_tool(self):
        events = []

        def model(messages, tools):
            if len(messages) == 1:
                return '{"type":"tool_call","name":"missing","arguments":{},"reason":"查询天气"}'
            return agent.demo_model(messages, tools)

        self.assertIn("未知工具", self.ask("测试", model=model, trace=events.append))
        self.assertEqual(events[0]["reason"], "查询天气")
        for raw in ("broken", "[]", '{"type":"final","answer":" "}',
                    '{"type":"final","answer":"ok","reason":1}'):
            self.assertIn("无法解析", self.ask("测试", model=lambda *_: raw))

    def test_model_failure_discards_uncommitted_todo(self):
        def model(messages, tools):
            if len(messages) == 1:
                return agent.tool_call("todo", action="add", content="未完成")
            raise RuntimeError("超时")

        with self.assertRaisesRegex(RuntimeError, "超时"):
            self.ask("测试", model=model)
        self.assertEqual(self.ask("查看待办"), "暂无待办。")

    def test_concurrent_update(self):
        def model(messages, tools):
            self.ask("帮我记录较新的待办")
            return agent.final("旧回答")

        with self.assertRaisesRegex(RuntimeError, "更新"):
            self.ask("并发测试", model=model)
        self.assertEqual(self.ask("查看待办"), "#1 较新的待办")
