from contextlib import asynccontextmanager
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx
from starlette.testclient import TestClient
from mcp.shared.memory import create_connected_server_and_client_session

from agent import child_environment
from agent_core import AgentError, Call, Turn
from domain import BASE, Service
from server import create_server
from providers import CompatibleModel
from web_app import create_app
from wire_composition import WIRE_DATABASE


class CompatibleTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_roundtrip_free_routing_and_continuation(self):
        payloads = []
        def handler(request):
            payloads.append(json.loads(request.content))
            msg = {"role": "assistant", "content": "Готово"} if len(payloads) == 2 else {
                "role": "assistant", "content": None, "reasoning_details": [{"type": "opaque"}],
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "list_inforesources", "arguments": "{}"}}]}
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop" if len(payloads) == 2 else "tool_calls", "message": msg}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = CompatibleModel(client, "openrouter/free", "test-secret", "rules", "https://openrouter.ai/api/v1")
            model.add_user("Найди ресурс")
            tools = [{"name": "list_inforesources", "inputSchema": {"type": "object"}}]
            turn = await model.step(tools)
            model.add_result(turn.calls[0], {"ok": True})
            self.assertEqual((await model.step(tools)).text, "Готово")
        self.assertEqual(payloads[0]["provider"]["max_price"], {"prompt": 0, "completion": 0})
        self.assertEqual(payloads[1]["messages"][-1]["tool_call_id"], "c1")
        self.assertIn("reasoning_details", payloads[1]["messages"][-2])

    async def test_truncated_response_and_unsafe_url_rejected(self):
        with self.assertRaises(AgentError):
            CompatibleModel(None, "m", "key", "", "http://example.com/v1")
        # A private LAN model server is allowed over plain HTTP without a key.
        model = CompatibleModel(None, "local", "", "rules", "http://192.168.0.216:1234/v1")
        self.assertEqual(model.url, "http://192.168.0.216:1234/v1/chat/completions")
        # Link-local (cloud metadata) must not pass as a local model server.
        with self.assertRaises(AgentError):
            CompatibleModel(None, "m", "key", "", "http://169.254.169.254/v1")
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200,
            json={"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "partial"}}]}))) as client:
            with self.assertRaises(AgentError):
                await CompatibleModel(client, "m", "k", "", "https://example.com/v1").step([])


class WebTests(unittest.TestCase):
    def args(self):
        return SimpleNamespace(provider="compatible", model="openrouter/free", base_url="https://openrouter.ai/api/v1",
                               mcp_url=None, transport="stdio", mode="snapshot")

    def test_model_selects_wire_and_mcp_supplies_the_percentage(self):
        def node(name, *children, **fields):
            return {"name": name, "successors": list(children), **fields}

        def grade(name, low, high):
            bounds = node("Числовой интервал", *(
                node(label, node("Значение", meta="Числовое значение", value=value))
                for label, value in (("Нижняя граница", low), ("Верхняя граница", high))
            ))
            chromium = node("Cr", node("%", value="%"), bounds, meta="Химический элемент")
            return node(name, node("Элементный состав", node("1", chromium)))

        first = grade("Св-00ТЕСТ1", 18, 20)
        second = grade("Св-00ТЕСТ2", 13, 15)
        export = node(WIRE_DATABASE, node("Тестовый раздел", first, second), title=WIRE_DATABASE,
                      code="4640093982686153198", id=1, type="КОРЕНЬ")

        @asynccontextmanager
        async def connector(args, env):
            server = create_server(Service("live", {}, exporter=lambda *a, **kw: export))
            async with create_connected_server_and_client_session(server) as session:
                yield session

        async def choose(client, url, payload, headers):
            request = payload["messages"][-1]["content"]
            if "Св-00ТЕСТ2" not in request:
                self.assertIn("1. Св-00ТЕСТ1", request)
                choice = "Св-00ТЕСТ1"
            else:
                self.assertIn("2. Св-00ТЕСТ2", request)
                choice = "2"
            return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": choice}}]}

        with patch("providers.post_json", side_effect=choose) as model:
            with TestClient(create_app(self.args(), {}, "test-key", connector=connector)) as client:
                headers = {"X-Chat-Token": client.get("/api/status").json()["token"]}
                session_id = ""

                def chat(question):
                    response = client.post("/api/chat", headers=headers,
                                           json={"session": session_id, "question": question})
                    self.assertEqual(response.status_code, 200, response.text)
                    return response.json()

                selected = chat("Выбери любую проволоку и напиши содержание хрома в ней")
                session_id = selected["session"]
                self.assertIn("Св-00ТЕСТ2", selected["answer"])
                self.assertIn("13–15%", selected["answer"])
                self.assertEqual(selected["grounding"]["status"], "cited")
                changed = chat("Выбери другую проволоку и напиши содержание хрома в ней")
                self.assertIn("Св-00ТЕСТ1", changed["answer"])
                self.assertIn("18–20%", changed["answer"])
                self.assertIn("36–40%", chat("Умножь на 2")["answer"])
        self.assertEqual(model.call_count, 2)

    def test_wire_followup_switches_records_and_keeps_verification_after_compaction(self):
        def node(name, *children, **fields):
            return {"name": name, "successors": list(children), **fields}

        def grade(name, maximum):
            value = node("Значение", meta="Числовое значение", value=maximum)
            chromium = node("Cr", node("%", value="%"), node("Не более", value), meta="Химический элемент")
            return node(name, node("Элементный состав", node("1", chromium))), value

        first, _ = grade("Св-00ТЕСТ1", 21)
        second, second_maximum = grade("Св-00ТЕСТ2", 26)
        export = node(WIRE_DATABASE, node("Тестовый раздел", first, second), title=WIRE_DATABASE,
                      code="4640093982686153198", id=1, type="КОРЕНЬ")

        @asynccontextmanager
        async def connector(args, env):
            server = create_server(Service("live", {}, exporter=lambda *a, **kw: export))
            async with create_connected_server_and_client_session(server) as session:
                yield session

        with patch("providers.post_json", side_effect=AssertionError("Wire reads must run without a model")) as model:
            with TestClient(create_app(self.args(), {}, "test-key", connector=connector)) as client:
                headers = {"X-Chat-Token": client.get("/api/status").json()["token"]}
                session_id = ""

                def chat(**body):
                    response = client.post("/api/chat", headers=headers, json={"session": session_id, **body})
                    self.assertEqual(response.status_code, 200, response.text)
                    return response.json()

                session_id = chat(question="Выбери проволоку Св-00ТЕСТ1")["session"]
                question = "Какое содержание хрома в выбранной марке?"
                original = chat(question=question)
                self.assertIn("Св-00ТЕСТ1", original["answer"])
                self.assertIn("≤ 21%", original["answer"])
                self.assertEqual(chat(question=question)["answer"], original["answer"])

                chat(question="Выбери проволоку Св-00ТЕСТ2")
                current = chat(question=question)
                self.assertIn("Св-00ТЕСТ2", current["answer"])
                self.assertIn("≤ 26%", current["answer"])
                self.assertEqual(current["grounding"]["status"], "cited")
                self.assertTrue(chat(action="compact")["compacted"])
                self.assertEqual(chat(action="verify", answer_index=original["answer_index"])["status"], "unavailable")
                self.assertEqual(chat(action="verify", answer_index=current["answer_index"])["status"], "verified")

                second_maximum["value"] = 25
                verified = chat(action="verify", answer_index=current["answer_index"])
                self.assertEqual([row["status"] for row in verified["results"]], ["changed", "changed"])
                fresh = chat(question=question)
                self.assertIn("≤ 25%", fresh["answer"])
                self.assertGreater(fresh["answer_index"], current["answer_index"])
        model.assert_not_called()

    def test_wire_calculation_reads_the_requested_element_and_keeps_its_grade(self):
        def node(name, *children, **fields):
            return {"name": name, "successors": list(children), **fields}

        def component(symbol, *bounds):
            return node(symbol, node("%", value="%"), *bounds, meta="Химический элемент")

        def number(value):
            return node("Значение", meta="Числовое значение", value=value)

        chromium = component("Cr", node("Числовой интервал",
                                       node("Нижняя граница", number(22)),
                                       node("Верхняя граница", number(25))))
        manganese = component("Mn", node("Не более", number(0.55)))
        grade = node("Св-01Х23Н28М3Д3Т", node("Элементный состав", node("7", chromium), node("3", manganese)))
        other = node("Св-08", node("Элементный состав", node("7", component("Cr", node("Не более", number(0.15))))))
        export = node(WIRE_DATABASE, node("Проволоки стальные", grade, other), title=WIRE_DATABASE,
                      code="4640093982686153198", id=1, type="КОРЕНЬ")

        @asynccontextmanager
        async def connector(args, env):
            server = create_server(Service("live", {}, exporter=lambda *a, **kw: export))
            async with create_connected_server_and_client_session(server) as session:
                yield session

        async def interpret(client, url, payload, headers):
            self.assertEqual(len(payload["messages"]), 2)
            self.assertEqual(payload["tools"], [])
            self.assertIn("поделить", payload["messages"][-1]["content"])
            # Extra claims from the model cannot change the grade or answer.
            content = json.dumps({"operation": "divide", "factor": 2, "symbol": "Cr",
                                  "grade": "Св-08", "result": 999})
            return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}]}

        with patch("providers.post_json", side_effect=interpret) as model:
            with TestClient(create_app(self.args(), {}, "test-key", connector=connector)) as client:
                headers = {"X-Chat-Token": client.get("/api/status").json()["token"]}
                session_id = ""

                def chat(question):
                    response = client.post("/api/chat", headers=headers,
                                           json={"session": session_id, "question": question})
                    self.assertEqual(response.status_code, 200, response.text)
                    return response.json()

                first = chat("Какое содержание марганца в проволоке Св-01Х23Н28М3Д3Т?")
                session_id = first["session"]
                self.assertIn("≤ 0,275%", chat("Раздели содержание марганца на 2")["answer"])
                typo = "содержание хрома нужно усножить нв 2"
                scaled = chat(typo)
                self.assertIn("Св-01Х23Н28М3Д3Т, Cr", scaled["answer"])
                self.assertIn("22–25% × 2 → **44–50%**", scaled["answer"])
                reads = [e["name"] for e in scaled["events"] if e["event"] == "tool_call"]
                self.assertIn("read_export_node", reads)
                sources = scaled["grounding"]["sources"]
                self.assertEqual({row["fields"]["value"] for row in sources}, {22, 25})
                self.assertTrue(all(row["trail"][2] == "Св-01Х23Н28М3Д3Т" for row in sources))
                self.assertIn("88–100%", chat(typo)["answer"])
                self.assertIn("22–25%", chat("Св-01Х23Н28М3Д3Т а есть ли в ней хром")["answer"])
                phrased = chat("Значение хрома надо поделить на два, пожалуйста, покажи расчёт")
                self.assertIn("Св-01Х23Н28М3Д3Т, Cr", phrased["answer"])
                self.assertIn("22–25% ÷ 2 → **11–12,5%**", phrased["answer"])
                self.assertIn("≤ 0,3%", chat("Умножь содержание хрома в Св-08 на 2")["answer"])
                self.assertIn("≥ -0,6%", chat("Раздели на -0,5")["answer"])
                self.assertIn("отличное от нуля", chat("Раздели на 0")["answer"])
        model.assert_called_once()

    def test_reproducible_chat_replays_model_but_reads_current_mcp_data(self):
        root = json.loads((BASE / "fixtures/root.json").read_text(encoding="utf-8"))
        exports = []
        requests = []

        def exporter(path, **kwargs):
            exports.append(path)
            return root.copy()

        @asynccontextmanager
        async def connector(args, env):
            server = create_server(Service("live", {}, exporter=exporter))
            async with create_connected_server_and_client_session(server) as session:
                yield session

        async def model_response(client, url, payload, headers=None):
            requests.append(payload)
            message = payload["messages"][-1]
            if message["role"] == "user":
                name, arguments = "list_inforesources", {"query": "Система единиц"}
            else:
                tool = json.loads(message["content"])
                if "resources" in tool["data"]:
                    name, arguments = "get_inforesource", {"path": tool["data"]["resources"][0]["path"]}
                else:
                    answer = f"{tool['data']['root']['comment']} (Вариант {len(requests)}). [{tool['evidence_refs'][0]['id']}]"
                    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": answer}}]}
            call = {"id": str(len(requests)), "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
            return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [call]}}]}

        args = self.args()
        args.base_url = "https://example.com/v1"
        args.model = "fixed-model"
        args.mode = "live"
        args.deterministic = True
        with patch("providers.post_json", side_effect=model_response):
            with TestClient(create_app(args, {}, "test-key", connector=connector)) as client:
                headers = {"X-Chat-Token": client.get("/api/status").json()["token"]}

                def ask(session=""):
                    response = client.post("/api/chat", headers=headers, json={
                        "question": "Прочитай описание системы единиц", "session": session})
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json()
                    calls = [e["name"] for e in result["events"] if e["event"] == "tool_call"]
                    self.assertEqual(calls, ["list_inforesources", "get_inforesource"])
                    self.assertEqual(result["grounding"]["status"], "cited")
                    return result, [e["replayed"] for e in result["events"] if e["event"] == "model_turn"]

                first, steps = ask()
                self.assertEqual(steps, [False, False, False])
                for session in (first["session"], ""):
                    repeat, steps = ask(session)
                    self.assertEqual(steps, [True, True, True])
                    self.assertEqual(repeat["answer"], first["answer"])
                    self.assertEqual(repeat["grounding"], first["grounding"])
                self.assertEqual(len(requests), 3)
                root["comment"] = "Обновлённое описание"
                revised, steps = ask(first["session"])
                self.assertEqual(steps, [True, True, False])
                self.assertIn("Обновлённое описание", revised["answer"])
                self.assertNotEqual(revised["grounding"], first["grounding"])
                self.assertEqual(len(requests), 4)
                self.assertEqual(len(exports), 4)

    def test_browser_chat_real_mcp_mocked_cloud_and_followup(self):
        async def model_response(client, url, payload, headers=None):
            history = payload["messages"]
            if history[-1]["role"] == "user":
                name, arguments = "list_inforesources", {"query": "Система единиц"}
            else:
                data = json.loads(history[-1]["content"])
                if "resources" in data.get("data", {}):
                    name, arguments = "count_graph", {"path": data["data"]["resources"][0]["path"], "depth": 0}
                else:
                    self.assertEqual(data["data"]["counts"]["node_occurrences"], 1)
                    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Снимок: 1 вершина, 0 связей. [" + data["evidence_refs"][0]["id"] + "]"}}]}
            return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                "tool_calls": [{"id": str(len(history)), "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}}]}

        with patch("providers.post_json", side_effect=model_response):
            with TestClient(create_app(self.args(), child_environment(), "test-secret")) as client:
                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/assets/app.js").status_code, 200)
                self.assertIn("frame-ancestors", client.get("/").headers["content-security-policy"])
                status = client.get("/api/status").json()
                self.assertNotIn("test-secret", json.dumps(status))
                headers = {"X-Chat-Token": status["token"]}
                self.assertEqual(client.post("/api/chat", json={"question": "x"}).status_code, 403)
                response = client.post("/api/chat", headers=headers, json={"question": "Найди ресурс и посчитай корень"})
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertIn("1 вершина", result["answer"])
                self.assertEqual(result["answer_index"], 1)
                self.assertEqual(result["grounding"]["status"], "cited")
                self.assertEqual(result["grounding"]["sources"][0]["source"], "saved_snapshot")
                calls = [e for e in result["events"] if e["event"] == "tool_call"]
                self.assertEqual([c["name"] for c in calls], ["list_inforesources", "count_graph"])
                self.assertEqual(calls[-1]["result"]["data"]["source"], "saved_snapshot")
                self.assertNotIn("test-secret", response.text)
                followup = client.post("/api/chat", headers=headers, json={"question": "Повтори", "session": result["session"]})
                self.assertEqual(followup.json()["session"], result["session"])
                # Verification re-reads the same export and reports a comparable digest.
                verify = client.post("/api/chat", headers=headers,
                                     json={"session": result["session"], "action": "verify",
                                           "answer_index": 1})
                self.assertEqual(verify.status_code, 200, verify.text)
                self.assertEqual(verify.json()["status"], "verified")
                self.assertIn("context", verify.json())
                # An index outside the stored answers is refused, not guessed.
                stale = client.post("/api/chat", headers=headers,
                                    json={"session": result["session"], "action": "verify",
                                          "answer_index": 99})
                self.assertEqual(stale.json()["status"], "unavailable")
                # Compaction is an operation on the stored dialogue, not a question.
                compact = client.post("/api/chat", headers=headers,
                                      json={"session": result["session"], "action": "compact"})
                self.assertEqual(compact.status_code, 200, compact.text)
                self.assertIn("compacted", compact.json())
                self.assertIn("context", compact.json())
                # Without a session there is nothing to verify or compact.
                self.assertEqual(client.post("/api/chat", headers=headers,
                                             json={"action": "verify"}).status_code, 409)
                self.assertEqual(client.post("/api/chat", headers=headers,
                                             json={"action": "compact"}).status_code, 409)
                self.assertEqual(client.post("/api/chat", headers=headers, json={"question": "x", "session": result["session"], "reset": True}).status_code, 200)
                self.assertEqual(client.post("/api/chat", headers=headers, json={"question": "x", "session": result["session"]}).status_code, 404)

    def test_folder_turn_uses_mcp_receipt_instead_of_model_text(self):
        path = "Загрузки/MCP-demo-test"

        class Model:
            def __init__(self, client):
                self.called = False

            def add_user(self, question):
                pass

            def add_result(self, call, result):
                pass

            async def step(self, tools):
                if self.called:
                    return Turn(text="Модель сообщает произвольный результат [Efake].")
                self.called = True
                return Turn(calls=[Call("delete", "delete_folder", {"path": path, "confirm_path": path})])

        for fund_session, expected, ok in (
            (None, ".\\run.ps1 serve --transport http --mode live --login --fund-login", False),
            (Mock(), "Папка перемещена в корзину в IACPaaS.", True),
        ):
            @asynccontextmanager
            async def connector(args, env):
                server = create_server(Service("live", {}, fund_session=fund_session))
                async with create_connected_server_and_client_session(server) as session:
                    yield session

            with self.subTest(expected=expected):
                app = create_app(self.args(), child_environment(), "test-secret",
                                 model_factory=Model, connector=connector)
                with TestClient(app) as client:
                    token = client.get("/api/status").json()["token"]
                    response = client.post("/api/chat", headers={"X-Chat-Token": token},
                                           json={"question": f"Перемести {path} в корзину"})
                    self.assertEqual(response.status_code, 200)
                    result = response.json()
                    self.assertIn(expected, result["answer"])
                    self.assertNotIn("Efake", result["answer"])
                    self.assertIsNone(result["grounding"])
                    call = next(event for event in result["events"] if event["event"] == "tool_call")
                    self.assertIs(call["result"]["ok"], ok)
                    if fund_session is not None:
                        fund_session.delete_folder.assert_called_once_with(path)

    def test_missing_key_and_origin_are_explicit(self):
        with TestClient(create_app(self.args(), child_environment(), "")) as client:
            token = client.get("/api/status").json()["token"]
            headers = {"X-Chat-Token": token}
            self.assertEqual(client.post("/api/chat", headers=headers, json={"question": "x"}).status_code, 503)
            self.assertEqual(client.post("/api/chat", headers={**headers, "Origin": "https://other.example"}, json={"question": "x"}).status_code, 403)
            self.assertEqual(client.post("/api/chat", headers=headers, json=[]).status_code, 400)

    def test_private_lan_model_needs_no_key(self):
        args = self.args()
        args.base_url = "http://192.168.0.216:1234/v1"
        args.model = "gpt-oss-20b"
        app = create_app(args, child_environment(), "")
        with TestClient(app) as client:
            status = client.get("/api/status").json()
            # Ready without a key: the LAN server is trusted like localhost.
            self.assertTrue(status["model_configured"])
        # A public host with the same empty key still needs a key.
        args.base_url = "https://api.example.com/v1"
        with TestClient(create_app(args, child_environment(), "")) as client:
            token = client.get("/api/status").json()["token"]
            response = client.post("/api/chat", headers={"X-Chat-Token": token}, json={"question": "x"})
            self.assertEqual(response.status_code, 503)
