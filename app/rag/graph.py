from langgraph.graph import END, START, StateGraph

from app.rag.debug import TurnDebug, activate, deactivate
from app.rag.nodes import TurnNodes
from app.rag.state import TurnState


def create_turn_graph(intent_service, welfare_service, model_factory):
    nodes = TurnNodes(intent_service, welfare_service, model_factory)
    graph = StateGraph(TurnState)
    graph.add_node("safety_gate", nodes.safety_gate)
    graph.add_node("route_turn", nodes.route)
    graph.add_node("resolve_context", nodes.resolve_context)
    graph.add_node("rewrite_query", nodes.rewrite_query)
    graph.add_node("expand_query", nodes.expand_query)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("generate", nodes.generate)
    graph.add_node("validate", nodes.validate)
    graph.add_node("finish", nodes.finish)
    graph.add_edge(START, "safety_gate")
    graph.add_conditional_edges("safety_gate", _next_step, {"continue": "route_turn", "finish": "finish"})
    graph.add_conditional_edges("route_turn", _after_route, {
        "resolve_context": "resolve_context", "generate": "generate", "finish": "finish",
    })
    graph.add_conditional_edges("resolve_context", _next_step, {"continue": "rewrite_query", "finish": "finish"})
    graph.add_edge("rewrite_query", "expand_query")
    graph.add_edge("expand_query", "retrieve")
    graph.add_conditional_edges("retrieve", _next_step, {"continue": "generate", "finish": "finish"})
    graph.add_edge("generate", "validate")
    graph.add_conditional_edges("validate", _next_step, {"continue": "generate", "finish": "finish"})
    graph.add_edge("finish", END)
    return graph.compile()


def _next_step(state: TurnState) -> str:
    return "finish" if "answer" in state else "continue"


def _after_route(state: TurnState) -> str:
    if "answer" in state:
        return "finish"
    return "generate" if "evidence" in state else "resolve_context"


async def run_turn(graph, state: TurnState, *, debug: TurnDebug | None = None) -> TurnState:
    if debug is None:
        return await graph.ainvoke(state)

    structure = graph.get_graph()
    debug.data["langgraph"] = {
        "nodes": list(structure.nodes),
        "edges": [
            {"from": edge.source, "to": edge.target, "conditional": edge.conditional}
            for edge in structure.edges
        ],
    }
    token = activate(debug)
    try:
        result = state
        async for mode, event in graph.astream(state, stream_mode=["updates", "values"]):
            if mode == "values":
                result = event
                continue
            for node, update in event.items():
                if not isinstance(update, dict):
                    continue
                debug.record(
                    "node", node=node,
                    route=update.get("route"), warnings=update.get("warnings", []),
                    attempts=update.get("attempts"),
                    evidence_ids=[hit["serv_id"] for hit in update.get("evidence", [])],
                )
        return result
    finally:
        deactivate(token)
