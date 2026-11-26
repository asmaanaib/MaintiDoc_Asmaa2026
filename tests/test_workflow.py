import asyncio
import json
import unittest

from src.agent.graph import build_maintidoc_graph
import src.mcp.server as mcp_server


def _payload(call_result) -> dict:
    sc = getattr(call_result, "structured_content", None)
    if isinstance(sc, dict):
        return sc
    content = getattr(call_result, "content", None) or []
    if content and hasattr(content[0], "text"):
        return json.loads(content[0].text)
    raise AssertionError(f"Format inattendu pour CallToolResult : {call_result!r}")


class _DummyRetriever:
    def retrieve_and_rerank(
        self,
        query,
        access_groups,
        initial_text_limit=8,
        initial_image_limit=2,
        top_k=3,
        min_rerank_score=None,
    ):
        return [
            {
                "content_snippet": "Voyant orange : vérifier alimentation secondaire.",
                "rerank_score": 0.92,
                "citation": {
                    "document_id": "manuel_san",
                    "page": 12,
                    "element_id": "fig_12_1",
                    "rerank_score": 0.92,
                },
            }
        ]


class TestMaintiDocWorkflow(unittest.TestCase):
    def test_mcp_lookup_and_approval_idempotence(self):
        async def _run():
            hist = _payload(
                await mcp_server.mcp.call_tool(
                    "get_equipment_history", {"equipment_id": "SAN-01", "user_role": "technician"}
                )
            )
            self.assertTrue(hist["ok"])
            self.assertGreaterEqual(hist["count"], 2)

            tickets = _payload(
                await mcp_server.mcp.call_tool(
                    "get_open_tickets", {"equipment_id": "SAN-01", "user_role": "technician"}
                )
            )
            self.assertTrue(tickets["ok"])

            blocked = _payload(
                await mcp_server.mcp.call_tool(
                    "create_ticket",
                    {
                        "equipment_id": "SAN-01",
                        "title": "Test SAN-01",
                        "description": "Verification alimentation",
                        "approval_token": "invalid-token",
                        "user_role": "technician",
                    },
                )
            )
            self.assertFalse(blocked["ok"])
            self.assertEqual(blocked["status"], "approval_required")

            token = mcp_server.register_human_approval(
                "SAN-01", "Test SAN-01", "Verification alimentation"
            )
            first = _payload(
                await mcp_server.mcp.call_tool(
                    "create_ticket",
                    {
                        "equipment_id": "SAN-01",
                        "title": "Test SAN-01",
                        "description": "Verification alimentation",
                        "approval_token": token,
                        "user_role": "technician",
                    },
                )
            )
            self.assertTrue(first["ok"])
            self.assertFalse(first["idempotent_replay"])

            replay = _payload(
                await mcp_server.mcp.call_tool(
                    "create_ticket",
                    {
                        "equipment_id": "SAN-01",
                        "title": "Test SAN-01",
                        "description": "Verification alimentation",
                        "approval_token": token,
                        "user_role": "technician",
                    },
                )
            )
            self.assertTrue(replay["ok"])
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["ticket"]["ticket_id"], first["ticket"]["ticket_id"])

        asyncio.run(_run())

    def test_graph_ticket_human_in_the_loop(self):
        graph = build_maintidoc_graph(
            _DummyRetriever(),
            llm_callable=lambda _prompt: "Vérifier alimentation (manuel_san, p.12, fig_12_1).",
        )

        state_pending = graph.invoke(
            {
                "question": "Voyant orange sur SAN-01, prépare un ticket",
                "search_query": "Voyant orange SAN-01",
                "access_groups": ["maint"],
                "top_k": 3,
                "min_rerank_score": 0.3,
                "attempt": 0,
                "max_attempts": 1,
            }
        )
        self.assertGreaterEqual(len(state_pending["mcp_history"]), 2)
        self.assertEqual(state_pending["ticket_draft"]["status"], "pending_human_approval")
        self.assertIsNone(state_pending["created_ticket"])

        state_approved = graph.invoke(
            {
                **state_pending,
                "human_approved": True,
            }
        )
        self.assertEqual(state_approved["created_ticket"]["status"], "open")
        self.assertEqual(state_approved["created_ticket"]["equipment_id"], "SAN-01")


if __name__ == "__main__":
    unittest.main()
