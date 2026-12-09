import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx

from agent_core import (Agent, AgentError, Call, Trace, Turn, FUND_LIST_QUERY,
                        follow_up_question, needs_data_content, needs_data_properties,
                        gas_class_list_question, gas_cleanest_question, gas_comparison_question,
                        gas_component_filter, gas_grade_question, gas_grades_list_question,
                        gas_pair_question, gas_ranking_question, gases_with_impurities_question,
                        catalog_list_question, catalog_count_question, catalog_largest_question,
                        pick_catalog_resource, inside_resource_question,
                        gas_grade_pair_question, gas_grades_count_question,
                        gas_dirtiest_question, gas_threshold_question,
                        gas_cleaner_than_question, resource_lookup_question,
                        folder_list_question, limit_list_question,
                        percent_ranking_question,
                        root_children_question,
                        should_replay_repeat, source_footer, strip_reasoning_leak)
from answer_evidence import audit_answer, collect_evidence
from domain import BASE
from providers import OpenAIModel, OllamaModel
from smoke import connect
from agent import child_environment


class ScriptedModel:
    """Explicit test double; never presented as actual model intelligence."""
    def __init__(self, turns):
        self.turns = iter(turns)
        self.results = []
        self.questions = []
        self.answers = []
        self.history = []

    def add_user(self, question):
        self.questions.append(question)
        self.history.append({"role": "user", "content": question})

    def add_assistant(self, text):
        self.answers.append(text)
        self.history.append({"role": "assistant", "content": text})

    def add_result(self, call, result):
        self.results.append(result)
        self.history.append({"role": "tool", "tool_name": call.name,
                             "content": json.dumps(result, ensure_ascii=False, sort_keys=True)})

    async def step(self, tools):
        value = next(self.turns)
        return value(self.results) if callable(value) else value


def read_events(trace, event):
    """Read a JSONL trace without depending on the web-only BrowserTrace buffer."""
    with open(trace.path, encoding="utf-8") as stream:
        return [row for row in map(json.loads, stream) if row.get("event") == event]


def live_search(reference="Enew", digest="same-export"):
    return {"ok": True, "data": {
        "resource": {"title": "База газов", "path": "Загрузки/База газов", "resource_id": "test"},
        "source": "live_api", "requested_depth": 10, "export_sha256": digest,
        "query": "N", "scanned_nodes": 12, "total_matches": 1, "matches_truncated": False,
        "matches": [{"evidence_id": reference, "pointer": "/successors/0", "trail": ["Марка А", "N"],
                     "fields": {"name": "N"}, "children": [], "children_truncated": False}]
    }}


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=BASE)
        self.trace = Trace(Path(self.temp.name), ["secret-test-token"])

    async def asyncTearDown(self):
        self.trace.close()
        self.temp.cleanup()

    async def test_multistep_discovery_read_recovery_both_real_transports(self):
        for transport in ("stdio", "http"):
            with self.subTest(transport=transport):
                def read_known(results):
                    path = results[-1]["data"]["resources"][0]["path"]
                    return Turn([Call("2", "get_inforesource", {"path": path})])

                def invalid_depth(results):
                    path = results[-1]["data"]["resource"]["path"]
                    return Turn([Call("3", "get_subgraph", {"path": path, "depth": 99})])

                def correct_depth(results):
                    self.assertEqual(results[-1]["error"]["code"], "INVALID_ARGUMENT")
                    path = results[0]["data"]["resources"][0]["path"]
                    return Turn([Call("4", "count_graph", {"path": path, "depth": 0})])

                def final_answer(results):
                    # Rule 17: a count from a read is cited by the statistics record.
                    ref = results[-1]["evidence_refs"][0]["id"]
                    return Turn(text=f"Снимок: 1 вершина, 0 связей. [{ref}]")

                model = ScriptedModel([Turn([Call("1", "list_inforesources", {"query": "Система"})]),
                                       read_known, invalid_depth, correct_depth, final_answer])
                async with connect(transport, "snapshot", child_environment()) as session:
                    agent = Agent(session, model, self.trace)
                    await agent.initialize()
                    answer = await agent.answer("Найди ресурс и посчитай корень")
                self.assertIn("1 вершина", answer)
                self.assertEqual(model.results[-1]["data"]["counts"]["node_occurrences"], 1)
                self.assertEqual(model.results[1]["data"]["source"], "saved_snapshot")

    async def test_policy_unknown_path_and_bad_json_no_mcp_execution(self):
        async with connect("stdio", "snapshot", child_environment()) as session:
            agent = Agent(session, None, self.trace)
            await agent.initialize()
            for call, expected in (
                (Call("1", "delete_resource", {"path": "x"}), "POLICY_DENIED"),
                (Call("2", "get_inforesource", {"path": "guessed"}), "PATH_NOT_DISCOVERED"),
                (Call("3", "list_inforesources", "not-json"), "INVALID_ARGUMENT"),
                (Call("4", "list_inforesources", {"extra": "hidden"}), "INVALID_ARGUMENT"),
            ):
                result = await agent.execute(call)
                self.assertEqual(result["error"]["code"], expected)

    async def test_graph_tools_are_offered_only_after_path_discovery(self):
        offered = []
        class DiscoveryModel:
            def add_user(self, text):
                pass
            def add_result(self, call, result):
                self.path = result["data"]["resources"][0]["path"]
            async def step(self, tools):
                offered.append({t["name"] for t in tools})
                if len(offered) == 1:
                    return Turn([Call("1", "list_inforesources", {"query": "Система единиц"})])
                return Turn(text="Ресурс найден.")
        async with connect("stdio", "snapshot", child_environment()) as session:
            agent = Agent(session, DiscoveryModel(), self.trace)
            await agent.initialize()
            await agent.answer("Найди ресурс")
        self.assertEqual(offered[0], {"list_inforesources", "list_fund_resources", "search_fund_content",
                                      "create_folder", "delete_folder"})
        self.assertIn("count_graph", offered[1])

    async def test_clarification_preserves_conversation(self):
        model = ScriptedModel([Turn(text="Какой ресурс нужно прочитать?"), Turn(text="Название принято.")])
        agent = Agent(None, model, self.trace)
        self.assertIn("ресурс", await agent.answer("Прочитай граф"))
        await agent.answer("Система единиц")
        self.assertEqual(model.questions, ["Прочитай граф", "Система единиц"])

    async def test_bounded_loop(self):
        model = ScriptedModel([Turn([Call("1", "unknown", {})])] * 5)
        agent = Agent(None, model, self.trace, max_rounds=2)
        with self.assertRaisesRegex(AgentError, "лимит шагов"):
            await agent.answer("Повторяй")
        self.assertEqual(len(model.results), 2)

    async def test_read_budget_returns_citable_scope_when_model_keeps_searching(self):
        path = "Загрузки/База газов"
        calls = []
        search = {"resource": {"title": "База газов", "path": path, "resource_id": "test"},
                  "source": "live_api", "requested_depth": 10, "export_sha256": "abc",
                  "query": "примес", "scanned_nodes": 12, "total_matches": 0,
                  "matches_truncated": False, "matches": []}

        class SearchingModel(ScriptedModel):
            async def step(self, tools):
                calls.append(tools)
                return await super().step(tools)

        model = SearchingModel([
            Turn([Call("1", "search_inforesource", {"path": path, "query": "примес"})]),
            Turn([Call("2", "search_inforesource", {"path": path, "query": "гелий"})]),
        ])
        agent = Agent(None, model, self.trace, max_rounds=1)
        with patch.object(agent, "execute", return_value={"ok": True, "data": search}) as execute:
            answer = await agent.answer("Какие общие примеси у водорода и гелия?")
        execute.assert_awaited_once()
        self.assertEqual(calls[-1], [])
        self.assertIn("Совпадений: 0", answer)
        self.assertEqual(agent.last_grounding["status"], "cited")
        source, = agent.last_grounding["sources"]
        self.assertEqual(source["resource"]["path"], path)
        self.assertEqual(source["fields"]["scanned_nodes"], 12)

    async def test_call_budget_stops_before_executing_batch(self):
        model = ScriptedModel([Turn([Call(str(i), "unknown", {}) for i in range(3)])])
        agent = Agent(None, model, self.trace, max_calls=2)
        with self.assertRaisesRegex(AgentError, "лимит вызовов"):
            await agent.answer("Запрос")
        self.assertEqual(model.results, [])

    async def test_gas_question_cannot_claim_search_without_fresh_reads(self):
        model = ScriptedModel([Turn(text="В базе газов примесей нет.")] * 2)
        agent = Agent(None, model, self.trace)
        answer = await agent.answer("Какие примеси у аргона?")
        self.assertIn("не получены записи", answer)
        self.assertNotIn("примесей нет", answer)

    async def test_json_pointer_is_not_sent_to_mcp_as_start(self):
        session = Mock()
        session.call_tool = AsyncMock()
        agent = Agent(session, None, self.trace)
        agent.tools = {name: {"inputSchema": {"type": "object"}} for name in ("get_subgraph", "count_graph")}
        agent.known_paths.add("Загрузки/База газов")
        for name in agent.tools:
            result = await agent.execute(Call("bad", name, {
                "path": "Загрузки/База газов", "start": "/successors/0/successors/1", "depth": 3}))
            self.assertEqual(result["error"]["code"], "INVALID_START_PATH")
            self.assertIn("analyze_gas_composition", result["error"]["hint"])
        session.call_tool.assert_not_awaited()

    async def test_specific_read_does_not_force_unrelated_fund_search(self):
        question = "Сравни ограничения содержания азота в двух марках аргона"
        model = ScriptedModel([
            Turn([Call("read", "search_inforesource", {"path": "Загрузки/База газов", "query": "N"})]),
            Turn(text="Запись азота [Enew].")])
        agent = Agent(None, model, self.trace)
        agent.tools = {"search_fund_content": {}}
        with patch.object(agent, "execute", return_value=live_search()) as execute:
            answer = await agent.answer(question)
        self.assertEqual(answer, "Запись азота [Enew].")
        self.assertEqual(model.questions, [question])
        execute.assert_awaited_once()
        self.assertEqual(agent.last_grounding["status"], "cited")

    async def test_label_trail_and_unconfirmed_platform_path_never_reach_mcp(self):
        session = Mock()
        session.call_tool = AsyncMock()
        agent = Agent(session, None, self.trace)
        agent.tools = {"get_subgraph": {"inputSchema": {"type": "object"}}}
        agent.known_paths.add("Загрузки/База технологических газов")
        trail = "База технологических газов/Моногазы/Газы на основе Аргона/Аргон газообразный высокой чистоты марка 6.0"
        for start, expected in ((trail, "INVALID_START_PATH"), (trail + ";", "UNCONFIRMED_START")):
            result = await agent.execute(Call("bad", "get_subgraph", {
                "path": "Загрузки/База технологических газов", "start": start, "depth": 3}))
            self.assertEqual(result["error"]["code"], expected)
        session.call_tool.assert_not_awaited()

    async def test_model_graph_schema_allows_only_resource_root(self):
        offered = []
        class CapturingModel(ScriptedModel):
            async def step(self, tools):
                offered.extend(tools)
                return Turn(text="Корень ресурса доступен.")
        async with connect("stdio", "snapshot", child_environment()) as session:
            agent = Agent(session, CapturingModel([]), self.trace)
            await agent.initialize()
            agent.known_paths.add("Загрузки/Система единиц физических величин")
            await agent.answer("Прочитай корень")
        for name in ("get_subgraph", "count_graph"):
            definition = next(t for t in offered if t["name"] == name)
            self.assertEqual(definition["inputSchema"]["properties"]["start"]["enum"], [""])
            self.assertNotIn("enum", agent.tools[name]["inputSchema"]["properties"]["start"])
        self.assertIn("read_export_node", {t["name"] for t in offered})

    async def test_identical_fresh_export_revalidates_previous_answer_sources(self):
        model = ScriptedModel([
            Turn([Call("read", "search_inforesource", {"path": "Загрузки/База газов", "query": "N"})]),
            Turn(text="Примесь из предыдущей записи [Eold].")])
        agent = Agent(None, model, self.trace)
        old = live_search("Eold")["data"]
        agent.evidence = {r["evidence_id"]: r for r in collect_evidence(old)}
        with patch.object(agent, "execute", return_value=live_search()):
            await agent.answer("Разбери состав ранее найденного аргона")
        self.assertEqual(agent.last_grounding["status"], "cited")
        source, = agent.last_grounding["sources"]
        self.assertEqual(source["evidence_id"], "Eold")
        self.assertTrue(source["revalidated"])
        self.assertEqual(len(model.questions), 1)

    async def test_changed_export_requires_corrected_answer_and_preserves_question(self):
        question = "Сравни содержание азота в двух марках аргона"
        model = ScriptedModel([
            Turn([Call("read", "search_inforesource", {"path": "Загрузки/База газов", "query": "N"})]),
            Turn(text="Устаревший предел [Eold]."),
            Turn(text="Обновлённый предел [Enew].")])
        agent = Agent(None, model, self.trace)
        agent.evidence = {r["evidence_id"]: r for r in collect_evidence(live_search("Eold")["data"])}
        with patch.object(agent, "execute", return_value=live_search(digest="changed-export")):
            answer = await agent.answer(question)
        self.assertEqual(answer, "Обновлённый предел [Enew].")
        self.assertEqual(agent.last_grounding["status"], "cited")
        self.assertIn(question, model.questions[-1])
        self.assertIn("Eold", model.questions[-1])
        self.assertIn("Enew", model.questions[-1])

    async def test_unknown_citations_are_repaired_once_and_never_silently_accepted(self):
        model = ScriptedModel([
            Turn([Call("read", "search_inforesource", {})]),
            Turn(text="Неподтверждённое [Efake]."),
            Turn(text="Всё ещё неподтверждённое [Efake].")])
        agent = Agent(None, model, self.trace)
        with patch.object(agent, "execute", return_value=live_search()):
            await agent.answer("Проверь примеси аргона")
        self.assertEqual(len(model.questions), 2)
        self.assertEqual(agent.last_grounding["status"], "invalid_citations")
        self.assertEqual(agent.last_grounding["unknown_citations"], ["Efake"])

    async def test_missing_data_recovery_keeps_original_component(self):
        question = "Сравни верхние пределы содержания азота в аргоновых газах"
        model = ScriptedModel([Turn(text="Ответ без чтения"),
                               Turn([Call("read", "search_inforesource", {"query": "N"})]),
                               Turn(text="Азот [Enew].")])
        agent = Agent(None, model, self.trace)
        with patch.object(agent, "execute", return_value=live_search()):
            await agent.answer(question)
        self.assertIn(question, model.questions[1])
        self.assertNotIn("Передай названия газов", model.questions[1])
        self.assertEqual(agent.last_grounding["status"], "cited")

    async def test_budget_finalizer_repairs_citations_without_losing_original_question(self):
        question = "Сравни содержание азота в аргоновых газах"
        model = ScriptedModel([Turn([Call("read", "search_inforesource", {})]),
                               Turn(text="Старый вывод [Efake]."),
                               Turn(text="Подтверждённая запись [Enew].")])
        agent = Agent(None, model, self.trace, max_rounds=1)
        with patch.object(agent, "execute", return_value=live_search()):
            answer = await agent.answer(question)
        self.assertEqual(answer, "Подтверждённая запись [Enew].")
        self.assertTrue(all(question in message for message in model.questions))
        self.assertEqual(agent.last_grounding["status"], "cited")

    async def test_repeated_gas_class_comparison_uses_live_analysis_without_model(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}

        def ref(identifier, *trail):
            return {"evidence_id": identifier, "trail": [title, "Моногазы", *trail]}

        left_group = "Газы на основе Водорода"
        right_group = "Газы на основе Аргона"
        comparison = {"resource": resource, "source": "live_api", "requested_depth": 10,
                      "groups": [{"group": ref("Ea1", left_group), "records": []},
                                 {"group": ref("Eb2", right_group), "records": []}],
                      "common_impurities": [{"component": "X",
                                             "left": ref("Ec3", left_group, "Марка А", "X"),
                                             "right": ref("Ed4", right_group, "Марка Б", "X")}]}
        model = ScriptedModel([])
        agent = Agent(None, model, self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}, "search_fund_content": {}}
        question = "Какие общие примеси указаны у газов на основе водорода и аргона? Покажи исходные записи с обеих сторон"
        results = [{"ok": True, "data": {"resources": [resource]}}, {"ok": True, "data": comparison}]
        with patch.object(agent, "execute", side_effect=results * 2) as execute:
            first = await agent.answer(question)
            second = await agent.answer(question)
        self.assertEqual(first, second)
        self.assertEqual(model.answers, [first, second])
        calls = [args.args[0] for args in execute.await_args_list]
        self.assertEqual([call.name for call in calls], ["list_inforesources", "analyze_gas_composition"] * 2)
        self.assertEqual(calls[1].arguments, {"path": resource["path"], "base": "водорода", "compare_with": "аргона"})
        self.assertIn("«Марка А» [Ec3] · «Марка Б» [Ed4]", second)
        self.assertEqual(agent.last_grounding["status"], "cited")
        self.assertEqual(len(agent.last_grounding["sources"]), 4)

    async def test_trace_redacts_known_secrets_and_credentials(self):
        self.trace.add("test", text="value secret-test-token", data={"Authorization": "Bearer hidden", "password": "hidden"})
        text = self.trace.path.read_text(encoding="utf-8")
        self.assertNotIn("secret-test-token", text)
        self.assertNotIn("hidden", text)
        self.assertIn("[REDACTED]", text)

    async def test_class_composition_fast_path_answers_with_evidence(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "a" * 64, "common_impurities": [],
                       "groups": [{"group": {"evidence_id": "Eg", "trail": [title, "Газы на основе Аргона"]},
                                   "matched_records": 1, "unranked_records": 0,
                                   "records": [{"record": {"evidence_id": "Er", "trail": [title, "Марка А"]},
                                                "base": "Ar",
                                                "shares": [{"components": ["O"], "relation": "≤",
                                                            "percent": "0.00003",
                                                            "evidence": {"evidence_id": "Eo", "trail": [title, "O"]}}]}]}]}
        model = ScriptedModel([Turn(text="Модель не должна вызываться.")])
        agent = Agent(None, model, self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}]):
            answer = await agent.answer("Какие примеси имеет аргон?")
        self.assertIn("O ≤ 0.00003 % [Eo]", answer)
        self.assertIn("шаг aaaaaaaaaaaa…", answer)
        self.assertEqual(agent.last_grounding["status"], "cited")
        self.assertEqual(model.questions, ["Какие примеси имеет аргон?"])
        # A transformation of that answer is not the same question: the model runs.
        self.assertFalse(should_replay_repeat("удвой количество элементов"))

    async def test_class_composition_fast_path_reports_missing_shares(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "b" * 64, "common_impurities": [],
                       "groups": [{"group": {"evidence_id": "Eg", "trail": [title, "Газы на основе Метана"]},
                                   "matched_records": 0, "unranked_records": 1, "records": []}]}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}]):
            answer = await agent.answer("Какие примеси имеет метан?")
        self.assertIn("Утверждать отсутствие примесей", answer)
        self.assertIn("1", answer)

    async def test_grade_question_uses_the_record_name_in_code(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        shared = {"group": {"evidence_id": "Eg", "trail": [title, "Газы на основе Аргона"]},
                  "unranked_records": 0, "matched_records": 2, "records": [
                      {"record": {"evidence_id": "Er6", "trail": [title, "Аргон марка 6.0"]},
                       "base": "Ar",
                       "shares": [{"components": ["Ar"], "relation": "≥", "percent": "99.9999",
                                   "evidence": {"evidence_id": "Ea", "trail": [title, "Ar"]}},
                                  {"components": ["O"], "relation": "≤", "percent": "0.00003",
                                   "evidence": {"evidence_id": "Eo", "trail": [title, "O"]}}]},
                      {"record": {"evidence_id": "Er5", "trail": [title, "Аргон марка 5.5"]},
                       "base": "Ar", "shares": []}]}
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "c" * 64, "common_impurities": [], "groups": [shared]}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}]):
            answer = await agent.answer("Аргон высокой чистоты марка 6,0")
        self.assertIn("Аргон марка 6.0", answer)
        self.assertIn("Ar: ≥ 99.9999 % [Ea]", answer)
        self.assertIn("O: ≤ 0.00003 % [Eo]", answer)
        self.assertNotIn("марка 5.5", answer)

    async def test_grade_question_reports_unknown_or_ambiguous_grade(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        records = [{"record": {"evidence_id": "Er1", "trail": [title, "Аргон высокой чистоты марка 6.0"]},
                    "base": "Ar", "shares": []},
                   {"record": {"evidence_id": "Er2", "trail": [title, "Аргон высокой чистоты марка 5.5"]},
                    "base": "Ar", "shares": []}]
        group = {"group": {"evidence_id": "Eg", "trail": [title, "Газы на основе Аргона"]},
                 "matched_records": 2, "unranked_records": 0, "records": records}
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "d" * 64, "common_impurities": [], "groups": [group]}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}] * 2):
            unknown = await agent.answer("Аргон марка 9.9")
            ambiguous = await agent.answer("Аргон высокой чистоты")
        self.assertIn("нет записи с указанием «9.9»", unknown)
        self.assertIn("подходит несколько записей", ambiguous)
        self.assertIn("Уточните марку", ambiguous)

    async def test_ranking_question_sorts_grades_in_code(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        def record(name, eid, value, relation="≥"):
            return {"record": {"evidence_id": eid, "trail": [title, name]}, "base": "Ar",
                    "shares": [{"components": ["Ar"], "relation": relation, "percent": value,
                                "evidence": {"evidence_id": eid + "s", "trail": [title, "Ar"]}}]}
        group = {"group": {"evidence_id": "Eg", "trail": [title, "Газы на основе Аргона"]},
                 "matched_records": 3, "unranked_records": 0,
                 "records": [record("Аргон марка 4.8", "E1", "99.99"),
                             record("Аргон марка 6.0", "E2", "99.9999"),
                             record("Аргон марка 5.5", "E3", "99.9995")]}
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "e" * 64, "common_impurities": [], "groups": [group]}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}] * 2):
            descending = await agent.answer("Отсортируй марки аргона по содержанию аргона")
            ascending = await agent.answer("Отсортируй марки аргона по возрастанию")
        self.assertLess(descending.index("марка 6.0"), descending.index("марка 5.5"))
        self.assertLess(descending.index("марка 5.5"), descending.index("марка 4.8"))
        self.assertLess(ascending.index("марка 4.8"), ascending.index("марка 6.0"))
        self.assertIn("≥ 99.9999 % [E2s]", descending)

    async def test_grades_list_question_counts_all_records(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        records = [{"record": {"evidence_id": f"E{i}", "trail": [title, name]}, "base": "Ar", "shares": []}
                   for i, name in enumerate(("Аргон марка 6.0", "Аргон марка 5.5", "Аргон марка 4.8"), 1)]
        group = {"group": {"evidence_id": "Eg", "trail": [title, "Газы на основе Аргона"]},
                 "matched_records": 3, "unranked_records": 1, "records": records}
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "f" * 64, "common_impurities": [], "groups": [group]}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}]):
            answer = await agent.answer("Покажи все марки аргона")
        self.assertIn("марки (3)", answer)
        self.assertIn("Аргон марка 4.8", answer)
        self.assertIn("без разобранного состава: 1", answer)

    async def test_pair_composition_fast_path_reads_both_classes(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        def composition(group_title, base, eid):
            return {"resource": resource, "source": "live_api", "requested_depth": 10,
                    "export_sha256": "a" * 64, "common_impurities": [], "groups": [
                        {"group": {"evidence_id": eid, "trail": [title, group_title]},
                         "matched_records": 1, "unranked_records": 0, "records": [
                             {"record": {"evidence_id": eid + "r", "trail": [title, f"{group_title} марка 1"]},
                              "base": base,
                              "shares": [{"components": [base], "relation": "≥", "percent": "99.9",
                                          "evidence": {"evidence_id": eid + "m", "trail": [title, base]}},
                                         {"components": ["O"], "relation": "≤", "percent": "0.001",
                                          "evidence": {"evidence_id": eid + "o", "trail": [title, "O"]}}]}]}]}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[
                listing, {"ok": True, "data": composition("Газы на основе Аргона", "Ar", "Ea")},
                {"ok": True, "data": composition("Газы на основе Гелия", "He", "Eh")}]):
            answer = await agent.answer("Какие примеси у аргона и гелия?")
        self.assertIn("Газы на основе Аргона", answer)
        self.assertIn("Газы на основе Гелия", answer)
        self.assertIn("O ≤ 0.001 % [Eao]", answer)
        self.assertIn("O ≤ 0.001 % [Eho]", answer)
        self.assertNotIn("Общие примеси", answer)

    async def test_structure_count_reads_a_deep_fragment_not_depth_zero(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "1"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        counts = {"resource": resource, "source": "live_api", "requested_depth": 3,
                  "export_sha256": "a" * 64,
                  "counts": {"node_occurrences": 65, "distinct_defined_ids": 60,
                             "definitions_without_id": 0, "link_occurrences": 64,
                             "edge_occurrences": 64, "scope": "returned_export_including_ancestors",
                             "full_graph_count": False}}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "count_graph": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": counts}]):
            answer = await agent.answer("Сколько связей в Базе технологических газов?")
        self.assertIn("связей: 64", answer)
        self.assertIn("фрагмента, а не полного графа", answer)
        calls = [e for e in read_events(self.trace, "tool_call") if e["name"] == "count_graph"]
        self.assertEqual(calls[0]["arguments"]["depth"], 3)

    async def test_structure_absence_at_depth_zero_is_blocked(self):
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.user_request = "Сколько связей в Базе технологических газов?"
        agent.structure_depth = 0
        answer = agent.finish("В базе нет связей: 0 рёбер.")
        self.assertIn("глубина 0", answer)
        self.assertIn("get_subgraph", answer)
        agent.user_request = "Сколько связей в Базе технологических газов?"
        agent.structure_depth = 2
        answer = agent.finish("В прочитанном фрагменте 15 связей.")
        self.assertIn("15 связей", answer)

    async def test_component_filter_and_threshold_use_one_export(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        group = {"group": {"evidence_id": "Eg", "trail": [title, "Газы на основе Аргона"]},
                 "matched_records": 2, "unranked_records": 0, "records": [
                     {"record": {"evidence_id": "Er6", "trail": [title, "Марка 6.0"]}, "base": "Ar",
                      "shares": [{"components": ["Ar"], "relation": "≥", "percent": "99.9999",
                                  "evidence": {"evidence_id": "Em", "trail": [title, "Ar"]}},
                                 {"components": ["O"], "relation": "≤", "percent": "0.00003",
                                  "evidence": {"evidence_id": "Eo", "trail": [title, "O"]}}]},
                     {"record": {"evidence_id": "Er1", "trail": [title, "Марка 1.0"]}, "base": "Ar",
                      "shares": [{"components": ["Ar"], "relation": "≥", "percent": "99.9",
                                  "evidence": {"evidence_id": "Em2", "trail": [title, "Ar"]}}]}]}
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "a" * 64, "common_impurities": [], "groups": [group]}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}] * 2):
            oxygen = await agent.answer("Какие марки аргона содержат кислород?")
            threshold = await agent.answer("Покажи марки аргона с чистотой не менее 99.999%")
        self.assertIn("Марка 6.0", oxygen)
        self.assertNotIn("Марка 1.0", oxygen)
        self.assertIn("O ≤ 0.00003 % [Eo]", oxygen)
        self.assertIn("≥ 99.999 %", threshold)
        self.assertIn("Марка 6.0", threshold)
        self.assertNotIn("Марка 1.0", threshold)

    async def test_grade_question_accepts_a_bare_grade_number(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        group = {"group": {"evidence_id": "Eg", "trail": [title, "Газы на основе Аргона"]},
                 "matched_records": 1, "unranked_records": 0, "records": [
                     {"record": {"evidence_id": "Er", "trail": [title, "Аргон марка 5.5"]}, "base": "Ar",
                      "shares": [{"components": ["Ar"], "relation": "≥", "percent": "99.9995",
                                  "evidence": {"evidence_id": "Em", "trail": [title, "Ar"]}}]}]}
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "a" * 64, "common_impurities": [], "groups": [group]}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}]):
            answer = await agent.answer("какой процент Ar в 5.5?")
        self.assertIn("марка 5.5", answer)
        self.assertIn("≥ 99.9995 % [Em]", answer)

    async def test_comparison_words_choose_intersection_or_side_by_side(self):
        # «что общего» / «сравни» ask for shared impurities; «чем отличаются» and
        # «в чём разница» ask for two descriptions. Both must leave the model path.
        for text in ("Что общего у аргона и гелия?", "Сравни аргон и гелий",
                     "Какие общие примеси у аргона и гелия?"):
            with self.subTest(text=text):
                self.assertEqual(gas_comparison_question(text), ("аргона", "гелия"))
                self.assertIsNone(gas_pair_question(text))
        for text in ("Чем отличаются аргон и гелий?", "В чём разница между аргоном и гелием?",
                     "Как различаются аргон и гелий?"):
            with self.subTest(text=text):
                self.assertEqual(gas_pair_question(text), ("аргона", "гелия"))
                self.assertIsNone(gas_comparison_question(text))

    async def test_bare_grade_number_names_one_record(self):
        self.assertEqual(gas_grade_question("Аргон 4.8"), ("аргона", "4.8"))
        self.assertEqual(gas_grade_question("марка 4.8 аргона"), ("аргона", "4.8"))
        # A percentage or a mixture share is not a grade name.
        self.assertIsNone(gas_grade_question("Аргон 99.999%"))
        self.assertIsNone(gas_grade_question("Сколько аргона в смеси 5.5?"))

    async def test_fund_listing_requires_the_word_fund(self):
        for text in ("покажи ресурсы фонда", "Покажи мои ресурсы в фонде",
                     "что есть в моём фонде", "Какие ресурсы в фонде?"):
            with self.subTest(text=text):
                self.assertTrue(FUND_LIST_QUERY.fullmatch(text.strip()))
        # The local catalog question must not be routed to the authenticated fund.
        for text in ("Какие базы данных доступны?", "Найди в фонде ресурс про медь",
                     "Что в фонде про аргон?"):
            with self.subTest(text=text):
                self.assertIsNone(FUND_LIST_QUERY.fullmatch(text.strip()))

    async def test_gases_with_impurity_scan_every_class_in_one_export(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        groups = [{"group": {"evidence_id": "Ea", "trail": [title, "Газы на основе Аргона"]},
                   "matched_records": 6, "unranked_records": 0, "records": [
                       {"record": {"evidence_id": "Ear", "trail": [title, "Аргон марка 6.0"]}, "base": "Ar",
                        "shares": [{"components": ["O"], "relation": "≤", "percent": "0.00003",
                                    "evidence": {"evidence_id": "Eao", "trail": [title, "O"]}}]}]},
                  {"group": {"evidence_id": "Eh", "trail": [title, "Газы на основе Гелия"]},
                   "matched_records": 9, "unranked_records": 0, "records": [
                       {"record": {"evidence_id": "Ehr", "trail": [title, "Гелий марка А"]}, "base": "He",
                        "shares": [{"components": ["O"], "relation": "≤", "percent": "0.0001",
                                    "evidence": {"evidence_id": "Eho", "trail": [title, "O"]}}]}]}]
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "c" * 64, "common_impurities": [], "groups": groups}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        calls = []
        replies = iter([listing, {"ok": True, "data": composition}])
        async def execute(call):
            calls.append(call)
            return next(replies)
        with patch.object(agent, "execute", side_effect=execute):
            answer = await agent.answer("Какие газы содержат кислород?")
        # One class listing + exactly one composition export, never one per class.
        self.assertEqual([call.name for call in calls], ["list_inforesources", "analyze_gas_composition"])
        self.assertEqual(calls[1].arguments["base"], "*")
        self.assertEqual(calls[1].arguments["compare_with"], "O")
        self.assertIn("Газы на основе Аргона", answer)
        self.assertIn("Газы на основе Гелия", answer)
        self.assertIn("O ≤ 0.00003 % [Eao]", answer)
        self.assertIn("Основной газ класса в примеси не засчитывается", answer)

    async def test_no_class_with_both_impurities_is_not_a_negative_claim(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "d" * 64, "common_impurities": [], "groups": []}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}]):
            answer = await agent.answer("Какие газы содержат примеси водорода и аргона?")
        self.assertIn("ограничение прочитанного экспорта", answer)
        self.assertNotIn("Примесей нет", answer)

    async def test_english_reasoning_leak_is_removed_but_formulas_kept(self):
        leak = ("We need number of marks (марок). The graph shows root with two successors.\n\n"
                "В базе 13 марок.\n\n**Источник:** живой API.")
        self.assertEqual(strip_reasoning_leak(leak), "В базе 13 марок.\n\n**Источник:** живой API.")
        # A Russian answer with Latin formulas or units is not a reasoning leak.
        for text in ("**Аргон** — Ar ≥ 99.9999 %\n\nCO₂ ≤ 0.00001 %",
                     "The share of Ar is 99.9999 %."):
            with self.subTest(text=text):
                self.assertEqual(strip_reasoning_leak(text), text)

    async def test_reasoning_leak_is_traced_when_the_answer_is_cleaned(self):
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.user_request = "Сколько марок в базе газов?"
        answer = agent.finish("We need the number of marks. The graph shows root.\n\nВ базе 13 марок.")
        self.assertEqual(answer, "В базе 13 марок.")
        self.assertIn("model_reasoning_leak",
                      [event.get("reason") for event in read_events(self.trace, "answer_guard")])

    async def test_class_list_and_database_total_are_in_code(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        groups = [{"group": {"evidence_id": "Ea", "trail": [title, "Газы на основе Аргона"]},
                   "matched_records": 6, "unranked_records": 0, "records": []},
                  {"group": {"evidence_id": "Eh", "trail": [title, "Газы на основе Гелия"]},
                   "matched_records": 10, "unranked_records": 1, "records": []}]
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "e" * 64, "common_impurities": [], "groups": groups}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}]):
            classes = await agent.answer("Перечисли классы газов")
        self.assertIn("классы газов (2)", classes)
        self.assertIn("Газы на основе Аргона", classes)
        self.assertIn("Всего записей в этих классах: **17**", classes)
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}]):
            total = await agent.answer("Сколько всего марок в базе газов?")
        self.assertIn("марок с разобранным составом: 16", total)
        self.assertIn("без разобранного числового состава: 1", total)

    async def test_source_footer_names_the_icpaas_resource_id(self):
        resource = {"title": "База технологических газов", "path": "Загрузки/База технологических газов",
                    "resource_id": "4640342395004619246"}
        line = source_footer(resource, {"requested_depth": 10, "export_sha256": "a" * 64})
        self.assertIn("id 4640342395004619246", line)
        self.assertIn("глубина 10", line)
        self.assertIn("шаг aaaaaaaaaaaa…", line)
        # A payload without a digest still yields a readable line, never a crash.
        self.assertNotIn("шаг", source_footer(resource, {"requested_depth": 2}))

    async def test_explicit_depth_question_reads_that_exact_depth(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "4640342395004619246"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        graph = {"resource": resource, "source": "live_api", "requested_depth": 2,
                 "requested_start": "", "export_sha256": "b" * 64, "complete_graph": False,
                 "warnings": [], "root": {"name": title, "successors": []},
                 "counts": {"node_occurrences": 16, "distinct_defined_ids": 16,
                            "definitions_without_id": 0, "link_occurrences": 0,
                            "edge_occurrences": 15,
                            "scope": "returned_export_including_ancestors", "full_graph_count": False}}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "get_subgraph": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": graph}]):
            answer = await agent.answer("Покажи подграф Базы технологических газов глубины 2")
        self.assertIn("**16** вершин", answer)
        self.assertIn("**15** связей", answer)
        self.assertIn("id 4640342395004619246", answer)
        self.assertIn("размер полученного фрагмента", answer)

    async def test_root_read_is_labelled_as_a_partial_read(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "1"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        graph = {"resource": resource, "source": "live_api", "requested_depth": 0,
                 "requested_start": "", "export_sha256": "c" * 64, "complete_graph": False,
                 "warnings": [], "root": {"name": title, "successors": []},
                 "counts": {"node_occurrences": 1, "distinct_defined_ids": 1,
                            "definitions_without_id": 0, "link_occurrences": 0,
                            "edge_occurrences": 0,
                            "scope": "returned_export_including_ancestors", "full_graph_count": False}}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "get_subgraph": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": graph}]):
            answer = await agent.answer("Прочитай корень Базы технологических газов")
        self.assertIn("глубины 0", answer)
        self.assertIn("Корень без потомков", answer)

    async def test_purity_maximum_and_presence_questions_take_fast_paths(self):
        for question in ("Какой газ самый чистый?", "Покажи самый чистый аргон",
                         "Аргон или гелий чище?", "Какой газ чище — аргон или гелий?"):
            with self.subTest(question=question):
                self.assertIsNotNone(gas_cleanest_question(question))
        self.assertEqual(gas_cleanest_question("Какой газ самый чистый?"), [])
        self.assertEqual(gas_cleanest_question("Аргон или гелий чище?"), ["аргона", "гелия"])
        # A numeric purity filter stays on the threshold path, not the maximum.
        self.assertIsNone(gas_cleanest_question("Есть ли аргон чище 99.9999%?"))
        self.assertEqual(gas_component_filter("Есть ли в аргоне кислород?"), ("аргона", "O"))
        self.assertEqual(gas_component_filter("Содержит ли аргон кислород?"), ("аргона", "O"))

    async def test_named_class_is_not_a_request_to_list_every_class(self):
        self.assertIsNone(gas_class_list_question("Покажи записи класса Газы на основе Аргона"))
        self.assertEqual(gas_grades_list_question("Покажи записи класса Газы на основе Аргона"), "аргона")
        # An ordering request must keep the ranking path, not a plain listing.
        self.assertIsNone(gas_grades_list_question("Покажи марки гелия по возрастанию"))
        self.assertEqual(gas_ranking_question("Покажи марки гелия по возрастанию"), ("гелия", False))

    async def test_negated_impurity_is_an_exclusion_not_an_inclusion(self):
        self.assertEqual(gases_with_impurities_question("Какие газы не содержат кислород?"),
                         (["O"], True))
        self.assertEqual(gases_with_impurities_question("Какие газы содержат кислород?"),
                         (["O"], False))
        # A purity phrase naming two gases is not an impurity scan.
        self.assertIsNone(gases_with_impurities_question("Какой газ чище — аргон или гелий?"))

    async def test_purity_maximum_compares_declared_lower_bounds(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        def group(name, symbol, record, relation, percent):
            return {"group": {"evidence_id": "E" + symbol, "trail": [title, name]},
                    "matched_records": 1, "unranked_records": 0, "records": [
                        {"record": {"evidence_id": "Er" + symbol, "trail": [title, record]},
                         "base": symbol,
                         "shares": [{"components": [symbol], "relation": relation, "percent": percent,
                                     "evidence": {"evidence_id": "Es" + symbol, "trail": [title, symbol]}}]}]}
        groups = [group("Газы на основе Аргона", "Ar", "Аргон марка 6.0", "≥", "99.9999"),
                  group("Газы на основе Гелия", "He", "Гелий марка 7.0", "≥", "99.99999")]
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "f" * 64, "common_impurities": [], "groups": groups}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}]):
            answer = await agent.answer("Аргон или гелий чище?")
        self.assertIn("Гелий марка 7.0", answer.splitlines()[0])
        self.assertIn("нижняя граница", answer)

    async def test_negated_impurity_answer_never_claims_physical_absence(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        groups = [{"group": {"evidence_id": "Ea", "trail": [title, "Газы на основе Аргона"]},
                   "matched_records": 0, "unranked_records": 0, "records": []}]
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "a" * 64, "common_impurities": [], "groups": groups}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}]):
            answer = await agent.answer("Какие газы не содержат кислород?")
        self.assertIn("не указана", answer)
        self.assertIn("а не «в газе нет примеси»", answer)
        self.assertNotIn("Примесей нет", answer)

    async def test_catalog_questions_are_answered_without_a_model_turn(self):
        resources = [{"resource_id": "1", "title": "База А", "path": "Загрузки/База А"},
                     {"resource_id": "2", "title": "База Б", "path": "Загрузки/База Б"}]
        listing = {"ok": True, "data": {"resources": resources, "total_matches": 2,
                                        "truncated": False, "source": "configured_catalog"}}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}}
        with patch.object(agent, "execute", side_effect=[listing, listing, listing, listing]):
            listed = await agent.answer("Покажи все базы")
            counted = await agent.answer("Сколько ресурсов в каталоге?")
            largest = await agent.answer("Какой ресурс самый большой?")
        self.assertIn("ресурсов: 2", listed)
        self.assertIn("Загрузки/База А", listed)
        self.assertIn("локальный настроенный каталог", listed)
        self.assertIn("2**", counted)
        # The catalog has no size field, so «самый большой» must not be invented;
        # the refusal still cites the listing as its proof.
        self.assertIn("не отдаёт размер", largest)
        self.assertIn("E", largest)

    async def test_catalog_listing_is_not_the_authenticated_fund(self):
        self.assertTrue(catalog_list_question("Покажи все базы"))
        self.assertTrue(catalog_list_question("Какие базы данных доступны?"))
        self.assertTrue(catalog_list_question("Какие ресурсы доступны в каталоге?"))
        self.assertTrue(catalog_count_question("Сколько ресурсов доступно в каталоге?"))
        self.assertTrue(catalog_largest_question("Какой ресурс самый большой?"))
        # «фонд» stays a fund question; a gas grade list stays a gas question.
        self.assertFalse(catalog_list_question("Покажи ресурсы фонда"))
        self.assertFalse(catalog_list_question("Покажи все марки аргона"))
        self.assertFalse(catalog_count_question("Сколько марок у гелия?"))

    async def test_catalog_rows_are_citable_references(self):
        from answer_evidence import audit_answer, collect_evidence
        data = {"source": "configured_catalog", "total_matches": 2, "truncated": False,
                "resources": [{"resource_id": "1", "title": "База А", "path": "Загрузки/База А"},
                              {"resource_id": "2", "title": "База Б", "path": "Загрузки/База Б"}]}
        sources = collect_evidence(data)
        self.assertEqual([item["fields"]["path"] for item in sources],
                         ["Загрузки/База А", "Загрузки/База Б"])
        self.assertEqual(len({item["evidence_id"] for item in sources}), 2)
        listing = {"ok": True, "data": data}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}}
        with patch.object(agent, "execute", side_effect=[listing]):
            answer = await agent.answer("Покажи все базы")
        refs = [item["evidence_id"] for item in sources]
        self.assertIn(refs[0], answer)
        self.assertIn(refs[1], answer)
        self.assertEqual(audit_answer(answer, {refs[0]: sources[0], refs[1]: sources[1]})["status"],
                         "cited")

    async def test_catalog_pick_prefers_the_resource_the_question_names(self):
        rows = [{"title": "База свойств материалов", "path": "Загрузки/База свойств материалов"},
                {"title": "Онтология базы свойств материалов", "path": "Загрузки/Онтология базы свойств материалов"},
                {"title": "База технологических газов", "path": "Загрузки/База технологических газов"}]
        self.assertEqual(pick_catalog_resource(rows, "Сколько связей в Онтологии базы свойств материалов?")["title"],
                         "Онтология базы свойств материалов")
        self.assertEqual(pick_catalog_resource(rows, "Сколько вершин в Базе свойств материалов?")["title"],
                         "База свойств материалов")
        self.assertEqual(pick_catalog_resource(rows, "Сколько связей в Базе технологических газов?")["title"],
                         "База технологических газов")

    async def test_inside_resource_search_shape(self):
        self.assertEqual(inside_resource_question("Найди в Базе технологических газов слово аргон"),
                         ("технологических газов", "аргон"))
        self.assertEqual(inside_resource_question("Найди в Базе свойств материалов медь"),
                         ("свойств материалов", "медь"))
        self.assertEqual(inside_resource_question("Поищи в ресурсе База свойств материалов запись про медь"),
                         ("База свойств материалов", "медь"))
        # A fund or plain catalog query is not an inside-resource search.
        self.assertIsNone(inside_resource_question("Найди в фонде ресурс про медь"))
        self.assertIsNone(inside_resource_question("Найди медь"))

    async def test_inside_resource_search_is_cited_and_bounded(self):
        resource = {"title": "База технологических газов",
                    "path": "Загрузки/База технологических газов", "resource_id": "1"}
        listing = {"ok": True, "data": {"resources": [resource], "total_matches": 1,
                                        "truncated": False}}
        found = {"resource": resource, "source": "live_api", "requested_depth": 10,
                 "export_sha256": "a" * 64, "query": "аргон", "scanned_nodes": 1480,
                 "total_matches": 1, "matches_truncated": False, "matches": [
                     {"evidence_id": "Eg1", "pointer": "/successors/0", "trail": [resource["title"], "Аргон"],
                      "fields": {"name": "Аргон"}, "children": [], "children_truncated": False}]}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "search_inforesource": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": found}]):
            answer = await agent.answer("Найди в Базе технологических газов слово аргон")
        self.assertIn("совпадений с «аргон»: 1", answer)
        self.assertIn("Аргон", answer)
        self.assertIn("Eg1", answer)
        self.assertIn("id 1", answer)

    async def test_two_grades_of_one_class_are_compared_in_code(self):
        self.assertEqual(gas_grade_pair_question("Что общего у марок аргона 6.0 и 4.8"),
                         ("аргона", "6.0", "4.8", "common"))
        self.assertEqual(gas_grade_pair_question("Чем отличаются марки аргона 6.0 и 4.8"),
                         ("аргона", "6.0", "4.8", "difference"))
        self.assertEqual(gas_grade_pair_question("Сравни марки аргона 6.0 и 5.5"),
                         ("аргона", "6.0", "5.5", "both"))
        # A threshold, a mixture and a single grade are not two-record comparisons.
        self.assertIsNone(gas_grade_pair_question("Марки аргона с чистотой не менее 99.9%"))
        self.assertIsNone(gas_grade_pair_question("Смесь аргона 6.0 и 4.8"))
        self.assertIsNone(gas_grade_pair_question("Аргон 6.0 и 4.8"))
        self.assertIsNone(gas_grade_pair_question("Сравни марки аргона и гелия"))

    async def test_grade_pair_comparison_uses_one_class_export(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        records = [
            {"record": {"evidence_id": "E6", "trail": [title, "Аргон марка 6.0"]}, "base": "Ar",
             "shares": [{"components": ["Ar"], "relation": "≥", "percent": "99.9999",
                         "evidence": {"evidence_id": "Ea6"}},
                        {"components": ["O"], "relation": "≤", "percent": "0.00003",
                         "evidence": {"evidence_id": "Eo6"}},
                        {"components": ["N"], "relation": "≤", "percent": "0.0001",
                         "evidence": {"evidence_id": "En6"}}]},
            {"record": {"evidence_id": "E4", "trail": [title, "Аргон марка 4.8"]}, "base": "Ar",
             "shares": [{"components": ["Ar"], "relation": "≥", "percent": "99.998",
                         "evidence": {"evidence_id": "Ea4"}},
                        {"components": ["O"], "relation": "≤", "percent": "0.0002",
                         "evidence": {"evidence_id": "Eo4"}},
                        {"components": ["H"], "relation": "≤", "percent": "0.0005",
                         "evidence": {"evidence_id": "Eh4"}}]}]
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "e" * 64, "common_impurities": [],
                       "groups": [{"group": {"evidence_id": "Eg", "trail": [title, "Газы на основе Аргона"]},
                                   "matched_records": 2, "unranked_records": 0, "records": records}]}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute",
                          side_effect=[listing, {"ok": True, "data": composition}]) as run:
            common = await agent.answer("Что общего у марок аргона 6.0 и 4.8")
        self.assertIn("Общие компоненты", common)
        self.assertIn("Ar", common)
        self.assertIn("O", common)
        self.assertNotIn("| H |", common)
        self.assertEqual(agent.last_grounding["status"], "cited")
        # Only the class export is read: no fund walk, no model turn.
        self.assertEqual([call.args[0].name for call in run.call_args_list],
                         ["list_inforesources", "analyze_gas_composition"])

    async def test_grade_pair_difference_shows_only_changed_components(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}
        records = [
            {"record": {"evidence_id": "E6", "trail": [title, "Аргон марка 6.0"]}, "base": "Ar",
             "shares": [{"components": ["Ar"], "relation": "≥", "percent": "99.9999",
                         "evidence": {"evidence_id": "Ea6"}},
                        {"components": ["O"], "relation": "≤", "percent": "0.00003",
                         "evidence": {"evidence_id": "Eo6"}}]},
            {"record": {"evidence_id": "E4", "trail": [title, "Аргон марка 4.8"]}, "base": "Ar",
             "shares": [{"components": ["Ar"], "relation": "≥", "percent": "99.998",
                         "evidence": {"evidence_id": "Ea4"}},
                        {"components": ["O"], "relation": "≤", "percent": "0.00003",
                         "evidence": {"evidence_id": "Eo4"}}]}]
        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "f" * 64, "common_impurities": [],
                       "groups": [{"group": {"evidence_id": "Eg", "trail": [title, "Газы на основе Аргона"]},
                                   "matched_records": 2, "unranked_records": 0, "records": records}]}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}]):
            answer = await agent.answer("Чем отличаются марки аргона 6.0 и 4.8")
        self.assertIn("Отличия", answer)
        self.assertIn("Ar", answer)
        # O has the same limit in both records, so it must not be listed as a difference.
        self.assertNotIn("| O |", answer)
        self.assertIn("Ea6", answer)

    async def test_multi_class_grade_count_is_per_class(self):
        self.assertEqual(gas_grades_count_question("Сколько марок у аргона и гелия?"),
                         ["аргона", "гелия"])
        self.assertEqual(gas_grades_count_question("Число марок гелия и азота"),
                         ["гелия", "азота"])
        # One class stays a list, the whole database stays a total.
        self.assertIsNone(gas_grades_count_question("Сколько марок у аргона?"))
        self.assertIsNone(gas_grades_count_question("Сколько всего марок в базе газов"))

    async def test_multi_class_grade_count_reads_each_class(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}

        def group(name, count):
            return {"group": {"evidence_id": "Eg" + name, "trail": [title, name]},
                    "matched_records": count, "unranked_records": 0, "records": []}

        argon = {"resource": resource, "source": "live_api", "requested_depth": 10,
                 "export_sha256": "a" * 64, "common_impurities": [],
                 "groups": [group("Газы на основе Аргона", 6)]}
        helium = {"resource": resource, "source": "live_api", "requested_depth": 10,
                  "export_sha256": "b" * 64, "common_impurities": [],
                  "groups": [group("Газы на основе Гелия", 10)]}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": argon},
                                                         {"ok": True, "data": helium}]):
            answer = await agent.answer("Сколько марок у аргона и гелия?")
        self.assertIn("Марок с разобранным составом: 16", answer)
        self.assertIn("Газы на основе Аргона", answer)
        self.assertIn("марок: 6", answer)
        self.assertIn("марок: 10", answer)

    async def test_dirtiest_gas_is_the_lowest_declared_bound(self):
        self.assertEqual(gas_dirtiest_question("Какой газ самый грязный?"), [])
        self.assertIsNone(gas_cleanest_question("Какой газ самый грязный?"))
        # «Аргон 6.0 или 5.5 чище?» compares two grades, not the whole database.
        self.assertEqual(gas_grade_pair_question("Аргон 6.0 или 5.5 чище?"),
                         ("аргона", "6.0", "5.5", "cleanest"))
        self.assertIsNone(gas_threshold_question("Аргон 6.0 или 5.5 чище?"))

    async def test_cleaner_than_scan_is_not_limited_to_the_named_class(self):
        self.assertEqual(gas_cleaner_than_question("Есть ли газы чище гелия?"), "гелия")
        self.assertEqual(gas_cleaner_than_question("Найди газ чище аргона"), "аргона")
        self.assertIsNone(gas_cleaner_than_question("Гелий или неон чище?"))
        # The same maximum, worded without «чистый».
        self.assertEqual(gas_cleanest_question("Какой газ содержит меньше всего примесей?"), [])
        self.assertEqual(gas_cleanest_question("Покажи газ с наибольшей долей основного вещества"), [])
        self.assertEqual(gas_cleanest_question("У какого газа самая высокая чистота?"), [])

    async def test_cleaner_than_answers_with_all_classes(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}

        def group(name, symbol, records):
            return {"group": {"evidence_id": "Eg" + name, "trail": [title, name]},
                    "matched_records": len(records), "unranked_records": 0, "records": records}

        def record(name, symbol, percent, ref):
            return {"record": {"evidence_id": "R" + ref, "trail": [title, name]}, "base": symbol,
                    "shares": [{"components": [symbol], "relation": "≥", "percent": percent,
                                "evidence": {"evidence_id": ref}}]}

        composition = {"resource": resource, "source": "live_api", "requested_depth": 10,
                       "export_sha256": "a" * 64, "common_impurities": [], "groups": [
                           group("Газы на основе Гелия", "He",
                                 [record("Гелий 7.0", "He", "99.99999", "Eh")]),
                           group("Газы на основе Аргона", "Ar",
                                 [record("Аргон 6.0", "Ar", "99.9999", "Ea")])]}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        with patch.object(agent, "execute", side_effect=[listing, {"ok": True, "data": composition}]):
            answer = await agent.answer("Есть ли газы чище гелия?")
        self.assertIn("Опорная запись", answer)
        self.assertIn("Гелий 7.0", answer)
        self.assertIn("Eh", answer)
        # Argon's bound is lower, so it must not be offered as «не ниже».
        self.assertNotIn("Аргон 6.0", answer)
        self.assertIn("нижняя граница", answer)

    async def test_resource_lookup_folder_and_limit_shapes(self):
        self.assertEqual(resource_lookup_question("Найди базу по металлам"), "металлам")
        self.assertEqual(resource_lookup_question("Найди ресурс с описанием единиц"),
                         "описанием единиц")
        self.assertEqual(resource_lookup_question("Есть ли база по полимерам?"), "полимерам")
        # An inside-resource search, a fund question and a multi-step task are not lookups.
        self.assertIsNone(resource_lookup_question("Найди в Базе технологических газов слово аргон"))
        self.assertIsNone(resource_lookup_question("Покажи ресурсы фонда"))
        self.assertIsNone(resource_lookup_question("Найди ресурс и посчитай корень"))

        self.assertEqual(folder_list_question("Покажи содержимое папки Загрузки"), "Загрузки")
        self.assertEqual(folder_list_question("Что есть в Загрузках?"), "Загрузки")
        self.assertEqual(folder_list_question("Список файлов в Загрузках"), "Загрузки")
        self.assertEqual(folder_list_question("Что находится в папке Загрузки?"), "Загрузки")
        self.assertIsNone(folder_list_question("Покажи все базы"))

        self.assertEqual(limit_list_question("Покажи первые 5 записей Базы свойств материалов"),
                         (5, "Базы свойств материалов"))
        self.assertEqual(limit_list_question("Выведи десять записей Базы технологических газов"),
                         (10, "Базы технологических газов"))
        self.assertIsNone(limit_list_question("Покажи все марки аргона"))

    async def test_resource_lookup_cites_the_catalog_row(self):
        resource = {"resource_id": "7", "title": "База металлопроволочных материалов",
                    "path": "Загрузки/База металлопроволочных материалов"}
        listing = {"ok": True, "data": {"resources": [resource], "total_matches": 1,
                                        "truncated": False, "source": "configured_catalog"}}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}}
        with patch.object(agent, "execute", side_effect=[listing, listing, listing]):
            answer = await agent.answer("Найди базу по металлам")
        self.assertIn("Найден ресурс", answer)
        self.assertIn("Загрузки/База металлопроволочных материалов", answer)
        self.assertIn("id 7", answer)
        self.assertEqual(agent.last_grounding["status"], "cited")

    async def test_fund_folder_without_session_is_honest(self):
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_fund_resources": {}}
        failure = {"ok": False, "error": {"code": "FUND_LOGIN_REQUIRED",
                                          "message": "Нужна веб-сессия IACPaaS.",
                                          "hint": "Запустите с --login --fund-login."}}
        with patch.object(agent, "execute", side_effect=[failure]):
            answer = await agent.answer("Покажи содержимое папки Загрузки")
        self.assertIn("FUND_LOGIN_REQUIRED", answer)
        self.assertIn("--login --fund-login", answer)
        self.assertIn("Загрузки", answer)

    async def test_first_records_answer_names_the_real_count(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "1"}
        listing = {"ok": True, "data": {"resources": [resource], "total_matches": 1,
                                        "truncated": False, "source": "configured_catalog"}}
        fragment = {"resource": resource, "source": "live_api", "requested_depth": 1,
                    "export_sha256": "a" * 64, "root": {"successors": [
                        {"name": "Моногазы"}, {"name": "Многокомпонентные газовые смеси"}]}}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "get_subgraph": {}}
        with patch.object(agent, "execute", side_effect=[listing, listing, listing,
                                                         {"ok": True, "data": fragment}]):
            answer = await agent.answer("Покажи первые 5 записей Базы технологических газов")
        self.assertIn("первые 2 из 2", answer)
        self.assertIn("Моногазы", answer)
        self.assertIn("не все записи вложенных веток", answer)

    async def test_percent_ranking_without_a_path_is_refused_honestly(self):
        self.assertEqual(percent_ranking_question(
            "Отранжируй записи Базы металлопроволочных материалов по проценту"),
            "Базы металлопроволочных материалов")
        # A gas class ranking and a transformation of a previous answer stay elsewhere.
        self.assertIsNone(percent_ranking_question("Отсортируй марки аргона по содержанию аргона"))
        self.assertIsNone(percent_ranking_question("Сократи и отсортируй записи по проценту"))

    async def test_percent_ranking_reports_that_there_is_nothing_to_rank(self):
        title = "База металлопроволочных материалов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "1"}
        listing = {"ok": True, "data": {"resources": [resource], "total_matches": 1,
                                        "truncated": False, "source": "configured_catalog"}}
        fragment = {"resource": resource, "source": "live_api", "requested_depth": 3,
                    "export_sha256": "a" * 64, "root": {"successors": [
                        {"name": "Свойство", "value": "предел прочности", "successors": []}]}}
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.tools = {"list_inforesources": {}, "get_subgraph": {}}
        with patch.object(agent, "execute", side_effect=[listing, listing, listing,
                                                         {"ok": True, "data": fragment}]):
            answer = await agent.answer("Отранжируй записи Базы металлопроволочных материалов по проценту")
        self.assertIn("не найдено чисел с единицей процента", answer)
        self.assertIn("угадывать процент нельзя", answer)
        self.assertEqual(agent.last_grounding["status"], "cited")

    async def test_repeat_of_an_operational_command_keeps_the_previous_answer(self):
        from generation import ModelReplay
        seen = []
        class OperationalModel(ScriptedModel):
            async def step(self, tools):
                seen.append([item.get("content") for item in self.history if item.get("role") == "assistant"])
                return next(self.turns)
        model = OperationalModel([
            Turn(text="Список: Ar, O, N."),
            Turn(text="Список удвоен: Ar, O, N, Ar, O, N."),
            Turn(text="Список удвоен ещё раз: 12 элементов."),
        ])
        agent = Agent(None, model, self.trace, replay=ModelReplay())
        await agent.answer("Покажи список для упражнения")
        first = await agent.answer("удвой количество элементов")
        second = await agent.answer("удвой количество элементов")
        self.assertNotEqual(first, second)
        # Each operation must see its own latest answer.
        self.assertIn("Список: Ar, O, N.", seen[1])
        self.assertIn(first, seen[2])
        decisions = read_events(self.trace, "repeat_decision")
        self.assertEqual([e["replay"] for e in decisions], [False, False, False])

    async def test_wire_changes_drop_old_measurement_and_repeated_arithmetic_uses_current_result(self):
        from wire_composition import WIRE_DATABASE

        def sources(grade, prefix, limits):
            resource = {"title": WIRE_DATABASE, "path": "Загрузки/" + WIRE_DATABASE}
            trail = [WIRE_DATABASE, "Стальные", grade, "Элементный состав", "7", "Cr"]
            base = {"resource": resource, "export_sha256": "a" * 64, "requested_depth": 10,
                    "source": "live_api"}
            bounds = {f"E{prefix}{index}": {**base, "evidence_id": f"E{prefix}{index}",
                      "trail": [*trail, "Числовой интервал", boundary, str(value)],
                      "fields": {"meta": "Числовое значение", "value": value}}
                      for index, (boundary, value) in enumerate(zip(("Нижняя граница", "Верхняя граница"), limits))}
            return {**bounds, f"E{prefix}record": {**base, "evidence_id": f"E{prefix}record", "trail": trail}}

        model = ScriptedModel([
            Turn(text="Первая марка, 18–20% [Eold0] [Eold1]."),
            Turn(text="Понял."),
            Turn(text="Другая марка [Eoldrecord]."),
            Turn(text="Другая марка [Enewrecord]."),
            Turn(text="Вторая марка, 13–15% [Enew0] [Enew1]."),
        ])
        agent = Agent(None, model, self.trace)
        agent.evidence.update(sources("Св-01Х19Н9", "old", (18, 20)))
        agent.evidence.update(sources("Св-06Х14", "new", (13, 15)))
        await agent.answer("Выбери проволоку с хромом и скажи его содержание")
        await agent.answer("Хорошо, понятно")
        question = "Умножь на 2"
        self.assertIn("36–40%", await agent.answer(question))
        self.assertIn("72–80%", await agent.answer(question))
        self.assertIn("Enewrecord", await agent.answer("Выбери другую проволоку"))
        missing = await agent.answer(question)
        self.assertIn("Св-06Х14", missing)
        self.assertIn("сначала запросите", missing)
        await agent.answer("Какой диапазон содержания указан у второй проволоки?")
        multiplied = await agent.answer("Умножь содержание хрома на 2")
        self.assertIn("26–30%", multiplied)
        self.assertEqual({row["evidence_id"] for row in agent.last_grounding["sources"]},
                         {"Enew0", "Enew1"})

    async def test_followup_transformation_cannot_reuse_sources_from_an_earlier_answer(self):
        model = ScriptedModel([Turn(text="Старое [Eold]."), Turn(text="Текущее [Enew]."),
                               Turn(text="Старое [Eold]."), Turn(text="Текущее кратко [Enew].")])
        agent = Agent(None, model, self.trace)
        for ref in ("Eold", "Enew"):
            result = live_search(reference=ref)["data"]
            agent.evidence[ref] = collect_evidence(result)[0]
        await agent.answer("Ответ 1")
        await agent.answer("Ответ 2")
        answer = await agent.answer("Сократи")
        self.assertIn("Текущее кратко", answer)
        self.assertEqual([row["evidence_id"] for row in agent.last_grounding["sources"]], ["Enew"])
        self.assertIn("Последний ответ:\nТекущее [Enew]", model.history[-3]["content"])

    async def test_repeat_of_a_question_that_read_data_still_replays(self):
        from generation import ModelReplay
        model = ScriptedModel([
            Turn([Call("1", "search_inforesource", {"path": "Загрузки/База газов", "query": "N"})]),
            Turn(text="Азот [Enew]."),
            Turn([Call("1", "search_inforesource", {"path": "Загрузки/База газов", "query": "N"})]),
            Turn(text="Азот [Enew]."),
        ])
        agent = Agent(None, model, self.trace, replay=ModelReplay())
        with patch.object(agent, "execute", return_value=live_search()):
            first = await agent.answer("Прочитай предел азота")
            second = await agent.answer("Прочитай предел азота")
        self.assertEqual(first, second)
        decisions = read_events(self.trace, "repeat_decision")
        self.assertEqual([e["replay"] for e in decisions], [False, True])

    async def test_multistep_phrase_is_not_read_as_a_resource_title(self):
        # Regression: the whole tail («… и перечисли классы …») was searched as a
        # catalog title, so a shipped example always found nothing.
        question = ("Найди базу свойств материалов и перечисли классы непосредственно "
                    "под её корнем. Укажи источник данных и глубину.")
        self.assertIsNone(resource_lookup_question(question))
        self.assertEqual(root_children_question(question), ("классы", "свойств материалов"))
        self.assertEqual(resource_lookup_question("Найди базу по металлам"), "металлам")
        self.assertEqual(resource_lookup_question("Найди ресурс и посчитай корень"), None)
        # A title phrase never swallows a second imperative.
        self.assertIsNone(resource_lookup_question("Найди базу газов и покажи записи"))

    async def test_root_children_fast_path_lists_only_immediate_children(self):
        title = "База свойств материалов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "7"}
        listing = {"ok": True, "data": {"source": "configured_catalog",
                                        "resources": [resource], "total_matches": 1}}
        export = {"resource": resource, "source": "live_api", "requested_depth": 1,
                  "export_sha256": "e" * 64,
                  "root": {"name": title, "successors": [
                      {"name": "Физические свойства", "meta": "Класс свойств", "successors": []},
                      {"name": "Механические свойства", "meta": "Класс свойств", "successors": []}]}}
        model = ScriptedModel([Turn(text="Модель не должна вызываться.")])
        agent = Agent(None, model, self.trace)
        agent.tools = {"list_inforesources": {}, "get_subgraph": {}}
        with patch.object(agent, "execute", side_effect=[
                listing, listing, listing, {"ok": True, "data": export}]):
            answer = await agent.answer("Перечисли классы под корнем Базы свойств материалов")
        self.assertIn("классы под корнем: 2", answer)
        self.assertIn("Физические свойства", answer)
        self.assertIn("Механические свойства", answer)
        self.assertIn("глубина 1", answer)
        self.assertEqual(agent.last_grounding["status"], "cited")
        self.assertEqual(model.questions, ["Перечисли классы под корнем Базы свойств материалов"])

    async def test_bare_follow_up_reuses_topic_and_list_grades(self):
        title = "База технологических газов"
        resource = {"title": title, "path": f"Загрузки/{title}", "resource_id": "test"}
        listing = {"ok": True, "data": {"resources": [resource]}}

        def composition(base, prefix, marks):
            # Evidence ids are hashes: ASCII hex, never Cyrillic letters.
            return {"resource": resource, "source": "live_api", "requested_depth": 10,
                    "export_sha256": "d" * 64, "common_impurities": [],
                    "groups": [{"group": {"evidence_id": f"Eg{prefix}",
                                          "trail": [title, f"Газы на основе {base}"]},
                                "matched_records": len(marks), "unranked_records": 0,
                                "records": [{"record": {"evidence_id": f"Er{prefix}{index}",
                                                        "trail": [title, mark]},
                                             "base": base[:2], "shares": []}
                                            for index, mark in enumerate(marks)]}]}

        argon = {"ok": True, "data": composition("Аргона", "a1", ["Аргон 6.0", "Аргон 5.5"])}
        helium = {"ok": True, "data": composition("Гелия", "b2", ["Гелий 10.0"])}
        model = ScriptedModel([])
        agent = Agent(None, model, self.trace)
        agent.tools = {"list_inforesources": {}, "analyze_gas_composition": {}}
        results = [listing, argon, helium, listing, argon, helium]
        with patch.object(agent, "execute", side_effect=results) as execute:
            count = await agent.answer("Сколько марок у аргона и гелия?")
            listed = await agent.answer("Какие?")
        self.assertIn("Марок с разобранным составом: 3", count)
        # The follow-up is a new read of both classes, not remembered text.
        self.assertIn("Марки названных классов — всего 3", listed)
        self.assertIn("Аргон 6.0 [Era10]", listed)
        self.assertIn("Гелий 10.0 [Erb20]", listed)
        self.assertEqual(len(execute.await_args_list), 6)
        self.assertEqual(agent.last_grounding["status"], "cited")
        # A bare word is not a topic on its own; it only works after a subject.
        fresh = Agent(None, ScriptedModel([]), self.trace)
        self.assertIsNone(fresh.follow_up)

    async def test_compact_history_keeps_whole_turns_and_summarises_old_ones(self):
        model = ScriptedModel([])
        model.history = [{"role": "system", "content": "rules"}]
        agent = Agent(None, model, self.trace)
        for index in range(6):
            model.add_user(f"Вопрос {index}")
            model.add_assistant(f"Ответ {index}")
        agent.answer_reads = [{"question": f"Q{index}", "reads": []} for index in range(6)]
        agent.last_answer_index = 6
        before = agent.context_stats()
        result = agent.compact_history(keep_turns=2)
        self.assertTrue(result["compacted"])
        self.assertEqual(result["dropped_turns"], 4)
        self.assertEqual(agent.context_stats()["turns"], 3)
        roles = [item["role"] for item in model.history]
        # System prefix, one summary pair, then two whole kept turns.
        self.assertEqual(roles, ["system", "user", "assistant", "user", "assistant",
                                 "user", "assistant"])
        self.assertIn("Вопрос 0", model.history[1]["content"])
        self.assertIn("не подтверждённые данные", model.history[1]["content"])
        self.assertGreater(before["characters"], 0)
        # Browser buttons keep their original indices after compaction.
        self.assertEqual([row["question"] for row in agent.answer_reads], ["Q4", "Q5"])
        self.assertEqual(agent.last_answer_index, 6)
        # Nothing left to drop: the second call is a no-op.
        self.assertFalse(agent.compact_history(keep_turns=2)["compacted"])

    async def test_verify_data_compares_fresh_export_digest_and_listing_rows(self):
        agent = Agent(None, ScriptedModel([]), self.trace)
        agent.turn_reads = [
            {"name": "get_subgraph", "arguments": {"path": "P", "depth": 1},
             "kind": "export", "export_sha256": "a" * 64, "depth": 1, "path": "P"},
            {"name": "list_inforesources", "arguments": {"query": ""},
             "kind": "listing", "snapshot": json.dumps([{"title": "T"}]), "path": None, "query": ""},
        ]
        same = {"ok": True, "data": {"resource": {"path": "P"}, "requested_depth": 1,
                                     "export_sha256": "a" * 64, "root": {"name": "R", "successors": []}}}
        listing = {"ok": True, "data": {"source": "configured_catalog", "resources": [{"title": "T"}]}}
        agent.answer_reads = [{"question": "Q", "reads": agent.turn_reads}]
        with patch.object(agent, "execute", side_effect=[same, listing]):
            result = await agent.verify_data(1)
        self.assertEqual(result["status"], "verified")
        self.assertEqual([row["status"] for row in result["results"]], ["verified", "verified"])
        # Verification uses a snapshot and never re-verifies its own reads.
        self.assertEqual(agent.turn_reads, agent.answer_reads[0]["reads"])

        failed = {"ok": False, "error": {"message": "Источник недоступен"}}
        with patch.object(agent, "execute", side_effect=[same, failed]):
            result = await agent.verify_data(1)
        self.assertEqual(result["status"], "error")
        self.assertEqual([row["status"] for row in result["results"]], ["verified", "error"])

        agent.answer_reads.append({"question": "Q2", "reads": [
            {"name": "get_subgraph", "arguments": {"path": "P", "depth": 1},
             "kind": "export", "export_sha256": "a" * 64, "depth": 1, "path": "P"}]})
        changed = {"ok": True, "data": {"resource": {"path": "P"}, "requested_depth": 1,
                                        "export_sha256": "b" * 64, "root": {"name": "R", "successors": []}}}
        with patch.object(agent, "execute", return_value=changed):
            result = await agent.verify_data(2)
        self.assertEqual(result["status"], "changed")
        self.assertEqual(result["results"][0]["before"], "a" * 12)
        self.assertEqual(result["results"][0]["after"], "b" * 12)

    async def test_verify_data_is_honest_without_a_verifiable_read(self):
        agent = Agent(None, ScriptedModel([]), self.trace)
        result = await agent.verify_data()
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("проверять нечего", result["note"])
        # An answer that is no longer stored cannot be checked by index.
        result = await agent.verify_data(3)
        self.assertEqual(result["status"], "unavailable")

    async def test_verify_followup_rechecks_its_cited_export_from_history(self):
        model = ScriptedModel([Turn(text="Другая марка [Enew].")])
        agent = Agent(None, model, self.trace)
        agent.tools = {"read_export_node": {}}
        earlier = live_search(digest="a" * 64)["data"]
        agent.evidence = {row["evidence_id"]: row for row in collect_evidence(earlier)}

        await agent.answer("Выбери другую")
        self.assertEqual(agent.turn_reads, [])
        index = agent.last_answer_index
        fresh = {"ok": True, "data": {"export_sha256": "a" * 64}}
        with patch.object(agent, "execute", return_value=fresh) as execute:
            result = await agent.verify_data(index)
        self.assertEqual(result["status"], "verified")
        call = execute.await_args.args[0]
        self.assertEqual(call.name, "read_export_node")
        self.assertEqual(call.arguments, {"path": "Загрузки/База газов", "pointer": "/successors/0",
                                         "export_sha256": "a" * 64, "depth": 10, "levels": 0, "max_nodes": 1})

    async def test_verify_reads_the_exports_of_the_chosen_answer(self):
        model = ScriptedModel([
            Turn([Call("1", "search_inforesource", {"path": "Загрузки/База газов", "query": "N"})]),
            Turn(text="Азот [Enew]."),
            Turn([Call("2", "search_inforesource", {"path": "Загрузки/База газов", "query": "O"})]),
            Turn(text="Кислород [Enew].")])
        agent = Agent(None, model, self.trace)
        agent.tools = {"search_inforesource": {}, "list_inforesources": {}}
        agent.known_paths.add("Загрузки/База газов")

        async def read(call):
            # Bypassing MCP still records the read the way execute() would.
            result = live_search()
            agent._record_verifiable_call(call, result["data"])
            return result

        with patch.object(agent, "execute", side_effect=read):
            await agent.answer("Что известно про азот?")
            await agent.answer("А что про кислород?")
        self.assertEqual([row["question"] for row in agent.answer_reads],
                         ["Что известно про азот?", "А что про кислород?"])
        self.assertEqual([row["reads"][0]["arguments"]["query"] for row in agent.answer_reads],
                         ["N", "O"])
        seen = []

        async def verify_read(call):
            seen.append(call.arguments)
            return live_search()

        with patch.object(agent, "execute", side_effect=verify_read):
            result = await agent.verify_data(1)
        self.assertEqual(result["status"], "verified")
        # The first answer's query is re-read, not the latest one.
        self.assertEqual(seen, [{"path": "Загрузки/База газов", "query": "N"}])

    async def test_property_question_without_a_read_is_not_answered_from_memory(self):
        model = ScriptedModel([Turn(text="Аргон тяжелее гелия.")] * 3)
        agent = Agent(None, model, self.trace)
        agent.tools = {"list_inforesources": {}}
        answer = await agent.answer("Что тяжелее — аргон или гелий?")
        self.assertIn("не прочитала ни одной записи", answer)
        self.assertNotIn("тяжелее гелия", answer)

    async def test_content_request_without_a_read_is_not_described_from_the_title(self):
        # Regression from live use: «найди базу газов и покажи записи» was answered
        # by describing the resource and its depth, with no read and no citations.
        self.assertTrue(needs_data_content("Найди базу газов и покажи записи"))
        self.assertTrue(needs_data_content("Сколько записей в базе?"))
        self.assertFalse(needs_data_content("Привет"))
        self.assertFalse(needs_data_content("Что тяжелее — аргон или гелий?"))
        model = ScriptedModel([Turn(text="В базе 42 записи на глубине 3.")] * 3)
        agent = Agent(None, model, self.trace)
        agent.tools = {"list_inforesources": {}, "get_subgraph": {}}
        answer = await agent.answer("Покажи записи базы")
        self.assertIn("не прочитала ни одной записи", answer)
        self.assertNotIn("42 записи", answer)

    async def test_gas_property_questions_are_detected_but_listings_are_not(self):
        for question in ("Что тяжелее — аргон или гелий?", "Чем дышат аквалангисты?",
                         "Какой газ используют для сварки?", "Из чего состоит воздух?"):
            self.assertTrue(needs_data_properties(question), question)
        for question in ("Покажи все базы", "Сколько ресурсов в каталоге?",
                         "Найди систему единиц физических величин"):
            self.assertFalse(needs_data_properties(question), question)
        for question in ("Какие?", "А какие?", "какие", "Перечисли", "Назови их"):
            self.assertTrue(follow_up_question(question), question)
        for question in ("Какие марки у аргона?", "Покажи все базы", "что"):
            self.assertFalse(follow_up_question(question), question)

    async def test_sentence_coverage_shows_which_claims_have_sources(self):
        from answer_evidence import sentence_coverage
        text = ("Смешивание аргона и кислорода не даёт реакции. "
                "В базе у марок указаны примеси CH4 и CO2 [Eabc]. "
                "Источник — «База технологических газов», глубина 10.")
        ledger = {"Eabc": {"evidence_id": "Eabc", "source": "live_api", "trail": ["x"]}}
        audit = audit_answer(text, ledger)
        self.assertEqual(audit["total_sentences"], 2)
        self.assertEqual(audit["cited_sentences"], 1)
        self.assertEqual(audit["coverage"], 0.5)
        self.assertIn("Смешивание", audit["unsupported_sentences"][0])
        self.assertEqual(sentence_coverage("Всё подтверждено [Eabc].")["coverage"], 1.0)

    async def test_uncited_answer_after_a_read_becomes_an_honest_scope(self):
        model = ScriptedModel([
            Turn([Call("1", "search_inforesource", {"path": "Загрузки/База газов", "query": "N"})]),
            Turn(text="Общие сведения без ссылок."),
            Turn(text="Всё ещё без ссылок.")])
        agent = Agent(None, model, self.trace)
        agent.tools = {"search_inforesource": {}, "list_inforesources": {}}
        agent.known_paths.add("Загрузки/База газов")
        with patch.object(agent, "execute", return_value=live_search()):
            answer = await agent.answer("Что известно про азот?")
        self.assertIn("Прямого подтверждения", answer)
        self.assertIn("Марка А", answer)
        self.assertNotIn("Общие сведения без ссылок", answer)
        self.assertEqual(model.questions[0], "Что известно про азот?")

class ProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_roundtrip_retains_reasoning_and_call_ids(self):
        requests = []
        def handler(request):
            body = json.loads(request.content)
            requests.append(body)
            self.assertFalse(body["store"])
            self.assertFalse(body["parallel_tool_calls"])
            if len(requests) == 1:
                return httpx.Response(200, json={"status": "completed", "output": [
                    {"type": "reasoning", "id": "r1", "summary": [], "encrypted_content": "test-encrypted"},
                    {"type": "function_call", "call_id": "call1", "name": "list_inforesources", "arguments": "{}"}]})
            self.assertEqual(body["input"][-1]["call_id"], "call1")
            self.assertEqual(body["input"][1]["encrypted_content"], "test-encrypted")
            return httpx.Response(200, json={"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "Готово"}]}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = OpenAIModel(client, "test-model", "test-secret", "instructions")
            model.add_user("Вопрос")
            turn = await model.step([])
            model.add_result(turn.calls[0], {"ok": True})
            self.assertEqual((await model.step([])).text, "Готово")

    async def test_ollama_roundtrip(self):
        requests = []
        def handler(request):
            body = json.loads(request.content)
            requests.append(body)
            self.assertNotIn("authorization", request.headers)
            if len(requests) == 1:
                return httpx.Response(200, json={"done": True, "message": {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "list_inforesources", "arguments": {"query": "единицы"}}}]}})
            self.assertEqual(body["messages"][-1]["tool_name"], "list_inforesources")
            return httpx.Response(200, json={"done": True, "message": {"role": "assistant", "content": "Ответ"}})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = OllamaModel(client, "test-model", "instructions")
            model.add_user("Вопрос")
            turn = await model.step([])
            model.add_result(turn.calls[0], {"ok": True})
            self.assertEqual((await model.step([])).text, "Ответ")

    async def test_provider_http_error_body_not_exposed(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(401, text="secret-body"))) as client:
            model = OpenAIModel(client, "test-model", "test-secret", "instructions")
            with self.assertRaises(AgentError) as error:
                await model.step([])
            self.assertIn("401", str(error.exception))
            self.assertNotIn("secret", str(error.exception))

    async def test_incomplete_response_not_presented_as_success(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"status": "incomplete", "output": []}))) as client:
            with self.assertRaises(AgentError):
                await OpenAIModel(client, "test", "test", "instructions").step([])

    async def test_compact_context_trims_lists_and_keeps_evidence(self):
        from agent_core import compact_tool_result
        data = {"resource": {"title": "T", "path": "P", "resource_id": "1"}, "source": "live_api",
                "requested_depth": 10, "export_sha256": "a" * 64,
                "matches": [{"evidence_id": f"E{i}", "pointer": f"/s/{i}", "trail": ["T"],
                             "fields": {"name": "x" * 900}, "children": [], "children_truncated": False}
                            for i in range(10)]}
        refs = [{"evidence_id": f"E{i}", "pointer": f"/s/{i}", "trail": ["T"], "export_sha256": "a" * 64,
                 "requested_depth": 10, "source": "live_api"} for i in range(10)]
        compact = compact_tool_result({"ok": True, "data": data}, refs)
        self.assertLessEqual(len(json.dumps(compact, ensure_ascii=False)), 12_000)
        self.assertLess(len(compact["data"]["matches"]), 10)
        self.assertIn("matches", compact["context_trimmed"])
        self.assertEqual([r["id"] for r in compact["evidence_refs"]], [f"E{i}" for i in range(10)])
        self.assertEqual(compact["data"]["export_sha256"], "a" * 64)
        # The export identity sits next to the ids, so the model copies it.
        self.assertEqual(compact["export"], {"export_sha256": "a" * 64, "requested_depth": 10,
                                             "source": "live_api"})

    async def test_compact_context_falls_back_for_oversized_payload(self):
        from agent_core import compact_tool_result
        data = {"root": {"successors": [{"name": "y" * 500, "successors": []} for _ in range(500)]}}
        compact = compact_tool_result({"ok": True, "data": data},
                                      [{"evidence_id": "E1", "pointer": "", "trail": ["T"],
                                        "export_sha256": "b" * 64, "requested_depth": 10,
                                        "source": "live_api"}], limit=2_000)
        self.assertLessEqual(len(json.dumps(compact, ensure_ascii=False)), 2_000)
        self.assertEqual(compact["evidence_refs"][0]["id"], "E1")
        # The hash survives even the fallback: without it the model cannot read further.
        self.assertEqual(compact["export"]["export_sha256"], "b" * 64)


if __name__ == "__main__":
    unittest.main()
