import io
import json
import os
import unittest
from unittest.mock import patch

import agent


class MultiToolTests(unittest.TestCase):
    def setUp(self):
        self.tools = agent.build_registry()
        self.events = []

    def ask(self, question, **options):
        self.events.clear()
        return agent.run_agent(question, agent.demo_model, self.tools, trace=self.events.append, **options)

    def test_direct_answer(self):
        self.assertEqual(self.ask("你好"), "你好！")
        self.assertEqual(self.events, [])

    def test_calculation(self):
        self.assertEqual(self.ask("计算 12 × 8"), "结果是 96。")
        self.assertEqual(self.ask("8 * 9"), "结果是 72。")
        self.assertEqual(self.ask("帮我计算 7 × 6，再把结果加上 10"), "结果是 52。")
        self.assertEqual(self.events[1]["arguments"], {"operation": "add", "a": 42, "b": 10})

    def test_weather_only(self):
        self.assertIn("有雨", self.ask("广州明天天气怎么样"))
        self.assertEqual([e["tool"] for e in self.events], ["search"])

    def test_rain_then_todo(self):
        answer = self.ask("帮我查一下广州明天的天气，如果下雨就提醒我带伞。")
        self.assertIn("有雨", answer)
        self.assertIn("已添加", answer)
        self.assertEqual([e["tool"] for e in self.events], ["search", "todo"])
        self.assertEqual(self.ask("查看我的待办"), "#1 明天带伞")

    def test_dry_or_unknown_does_not_write(self):
        for city in ("北京", "深圳"):
            with self.subTest(city=city):
                self.ask(f"查一下{city}明天天气，如果下雨提醒我带伞")
                self.assertEqual([e["tool"] for e in self.events], ["search"])
                self.assertEqual(self.ask("查看我的待办"), "暂无待办。")

    def test_decision_depends_on_tool_result(self):
        # 同一个广州问题，替换搜索结果后也应改变下一步。
        self.tools["search"] = agent.Tool("search", "测试", agent.SEARCH.schema,
                                          lambda query: {"text": "晴", "rain": False})
        self.assertIn("晴", self.ask("查一下广州明天天气，如果下雨提醒我带伞"))
        self.assertEqual(len(self.events), 1)

    def test_delete_first_uses_current_id(self):
        self.ask("帮我记录明天学习 Python")
        self.ask("帮我记录准备面试")
        self.assertIn("明天学习 Python", self.ask("删除第一条待办"))
        self.assertEqual(self.ask("查看我的待办"), "#2 准备面试")
        self.ask("删除第一条待办")
        self.assertEqual([e["arguments"] for e in self.events],
                         [{"action": "list"}, {"action": "delete", "todo_id": 2}])
        self.assertEqual(self.ask("删除第一条待办"), "暂无待办。")
        self.assertIn("#3", self.ask("帮我记录读书"))

    def test_separate_registries(self):
        self.ask("帮我记录学习 Python")
        other = agent.build_registry()
        self.assertEqual(other["todo"].execute(action="list"), [])
        self.assertEqual(self.ask("查看待办"), "#1 学习 Python")

    def test_bad_arguments_reach_model_without_modifying_store(self):
        self.ask("帮我记录读书")
        for arguments in ({"action": "add", "content": " "}, {"action": "add"},
                          {"action": "delete", "todo_id": True}, {"action": "delete", "todo_id": 7},
                          {"action": "list", "content": "多余参数"}, {"action": "clear"}):
            with self.subTest(arguments=arguments):
                def bad_model(messages, tools):
                    if len(messages) == 1:
                        return agent.tool_call("todo", **arguments)
                    return agent.demo_model(messages, tools)

                answer = agent.run_agent("测试", bad_model, self.tools, trace=self.events.append)
                result = self.events[-1]["result"]
                self.assertFalse(result["ok"])
                self.assertEqual(answer, result["error"])
                self.assertEqual(self.ask("查看待办"), "#1 读书")

    def test_step_limit_prevents_unfinished_write(self):
        answer = self.ask("查一下广州明天天气，如果下雨提醒我带伞", max_steps=2)
        self.assertIn("上限", answer)
        self.assertEqual(self.ask("查看待办"), "暂无待办。")

    @patch.dict(os.environ, OPENAI_API_KEY="offline-test")
    @patch("agent.urllib.request.urlopen")
    def test_real_model_protocol_offline(self, urlopen):
        def reply(content):
            choice = {"finish_reason": "stop", "message": {"content": content}}
            return io.BytesIO(json.dumps({"choices": [choice]}).encode())

        urlopen.side_effect = [
            reply(agent.tool_call("search", query="广州明天天气")),
            reply(agent.tool_call("todo", action="add", content="明天带伞")),
            reply(agent.final("已添加")),
        ]
        answer = agent.run_agent("查一下广州明天天气，如果下雨提醒我带伞", agent.real_model, self.tools)
        self.assertEqual(answer, "已添加")
        history = json.loads(urlopen.call_args.args[0].data)["messages"]
        definitions = json.loads(history[0]["content"].removeprefix(agent.SYSTEM_PROMPT))
        self.assertEqual([item["name"] for item in definitions], ["calculator", "search", "todo"])
        self.assertEqual([m["role"] for m in history],
                         ["system", "user", "assistant", "user", "assistant", "user"])
        self.assertIn("广州明天有雨", history[3]["content"])
        self.assertIn("明天带伞", history[5]["content"])


if __name__ == "__main__":
    unittest.main()
