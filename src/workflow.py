from typing import TypedDict, Any
from langgraph.graph import StateGraph, START, END

from .agents import planning_agent, safety_agent, execution_agent
from .model import predict_symptom_text


class MedicalWorkflowState(TypedDict, total=False):
    symptom_text: str
    age: int
    duration: int
    planned: dict
    safety: dict
    prediction: Any
    execution: dict
    model: Any


def planning_node(state: MedicalWorkflowState):
    planned = planning_agent(
        state.get("symptom_text", ""),
        state.get("age"),
        state.get("duration")
    )
    return {"planned": planned}


def safety_node(state: MedicalWorkflowState):
    return {"safety": safety_agent(state["planned"])}


def route_after_safety(state: MedicalWorkflowState):
    # Safety screen takes priority. Never call the classifier if a warning phrase is found.
    if state["safety"]["urgent"]:
        return "execution"
    return "classification"


def classification_node(state: MedicalWorkflowState):
    prediction = predict_symptom_text(state["model"], state["symptom_text"])
    return {"prediction": prediction}


def execution_node(state: MedicalWorkflowState):
    return {"execution": execution_agent(state["safety"], state.get("prediction"))}


def build_medical_workflow():
    graph = StateGraph(MedicalWorkflowState)
    graph.add_node("planning", planning_node)
    graph.add_node("safety_screening", safety_node)
    graph.add_node("classification", classification_node)
    graph.add_node("execution_agent", execution_node)

    graph.add_edge(START, "planning")
    graph.add_edge("planning", "safety_screening")
    graph.add_conditional_edges(
        "safety_screening",
        route_after_safety,
        {
            "classification": "classification",
            "execution": "execution_agent"
        }
    )
    graph.add_edge("classification", "execution_agent")
    graph.add_edge("execution_agent", END)
    return graph.compile()


def run_medical_workflow(workflow, symptom_text, age, duration, model):
    initial_state = {
        "symptom_text": symptom_text,
        "age": age,
        "duration": duration,
        "model": model
    }
    return workflow.invoke(initial_state)
