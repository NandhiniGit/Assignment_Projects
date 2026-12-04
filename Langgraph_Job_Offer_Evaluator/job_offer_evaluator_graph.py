# =============================================================================
# Job Offer Evaluator -- A LangGraph Project
# =============================================================================
#
# This project teaches you how LangGraph works by building a job offer evaluator graph
# that suggests whether to accept or negotiate the offer.
#
# WHAT THIS DOES:
# A user enters the job offer and his current situation,
# The system runs 3 suggestion engines in PARALLEL 
# (compensation, growth, worklife), then a decision node picks the
# best approach and routes to either accept the offer or 
# negotiate the offer
#
# LANGGRAPH CONCEPTS COVERED:
# 1. State Management (Pydantic) -- job offer and the user's current situation flows through the graph
# 2. Nodes -- each function does one job (evaluating compensation, evaluating growth potential, etc.)
# 3. Parallel Execution -- 3 suggestion nodes run at the same time
# 4. Fan-in -- waiting for all 3 suggestions before decide whether to accept or negotiate the offer
# 5. Conditional Edges -- routing to accept vs negotiate based on the decision
# 6. Graph Compilation -- turning the graph definition into a runnable app
#
# GRAPH STRUCTURE:
#
#   START
#     |
#   understand_offer_situation
#     |
#     +---> evaluate_compensation --------+
#     |                               |
#     +---> evaluate_growth_potential ------+---> decide_accept_or_negotiate
#     |                               |         |
#     +---> evaluate_work_life_fit ---------+    (conditional)
#                                        /                   \
#                                   accept?                  negotiate?
#                                     |                           |
#                          offer_acceptance_summary       offer_negotiation_plan
#                                     |                           |
#                                    END                         END
#
# HOW TO RUN:
#   python job_offer_evaluator_graph.py
#
# DEPENDENCIES (same as requirements.txt):
#   langgraph, langchain-openai, python-dotenv, pydantic
#
# =============================================================================

import sys
import operator
import json
from typing import Annotated

from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()


class OfferEvaluatorState(BaseModel):
    job_offer: str = ""
    compensation_evaluation: str = ""
    growth_evaluation: str = ""
    worklife_evaluation: str = ""
    needs_negotiation: bool = False
    decision_reason: str = ""
    final_suggestion: str = ""
    messages: Annotated[list, operator.add] = []


llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.7)


def understand_offer_situation(state: OfferEvaluatorState) -> dict:
    response = llm.invoke(
        f"You are a Job Offer Understanding Specialist. "
        f"Your responsibility is to understand the job offer details and the user's current professional situation."
        f"User's Job Offer and current situation: '{state.job_offer}'. "
        f"Analyze the user's input and extract the following information:"
        f"User's current employment status and current salary (if provided)."
        f"User's expected salary."
        f"Offered job title and responsibilities."
        f"Offered base salary, bonus, and benefits."
        f"Job location and work arrangement (remote, hybrid, or onsite)."
        f"Expected working hours and commute."
        f"User's career goals and learning interests."
        f"User's priorities and expectations from the new job."
        f"Organize the information clearly.Do not make assumptions."
        f"Identify any important missing information that could affect the evaluation."
        f"Return a structured summary that can be consumed by the three evaluation specialists."
    )
    return {
        "messages": [f"[understand_offer_situation] {response.content}"]
    }


def evaluate_compensation(state: OfferEvaluatorState) -> dict:
    response = llm.invoke(
        f"You are a Job Compensation Evaluation Specialist. "
        f"Evaluate the financial aspects of the job offer using the user's information. "
        f"User's Job Offer and current situation: '{state.job_offer}'. "
        f"Identify whether the compensation meets the user's expectations."
        f"Highlight positive and negative aspects."
        f"Identify areas where the user could negotiate."
        f"Return Compensation rating: Excellent/Good/Average/Poor/Insufficient Information."
        f"Also return Strengths, Weaknesses, Negotiation opportunities."
    )
    return {
        "compensation_evaluation": response.content,
        "messages": [f"[evaluate_compensation] Done"]
    }


def evaluate_growth_potential(state: OfferEvaluatorState) -> dict:
    response = llm.invoke(
        f"You are a Career Growth Evaluation Specialist. "
        f"Evaluate the opportunity based on the user's career goals, interests, skills and long-term professional aspirations."
        f"User's Job Offer and current situation: '{state.job_offer}'. "
        f"Identify opportunities for professional growth."
        f"Highlight any skill gaps or limitations."
        f"Consider whether the role is suitable for the User's long-term goals."
        f"Return the Growth rating: Excellent / Good / Average / Poor / Insufficient Information."
        f"Also return Growth and Skill development opportunities, Limitations, Overall career growth assessment."
    )
    return {
        "growth_evaluation": response.content,
        "messages": [f"[evaluate_growth_potential] Done"]
    }


def evaluate_work_life_fit(state: OfferEvaluatorState) -> dict:
    response = llm.invoke(
        f"You are a Work-Life Balance Evaluation Specialist."
        f"Evaluate the job offer based on the User's personal priorities, lifestyle, and work preferences."
        f"User's Job Offer and current situation: '{state.job_offer}'. "
        f"Identify factors that support a healthy work-life balance."
        f"Highlight potential challenges."
        f"Evaluate whether the work arrangement matches the user's preferences."
        f"Return Work-life fit rating: Excellent / Good / Average / Poor / Insufficient Information."
        f"Also, return the Positive factors, Potential challenges, Areas for negotiation, Overall work-life fit assessment."
    )
    return {
        "worklife_evaluation": response.content,
        "messages": [f"[evaluate_work_life_fit] Done"]
    }


def decide_accept_or_negotiate(state: OfferEvaluatorState) -> dict:
    response = llm.invoke(
        f"You are a Job Offer Decision Specialist. User's Job Offer and current situation: '{state.job_offer}'.\n\n"
        f"Here are three suggestions from specialists:\n\n"
        f"COMPENSATION:\n{state.compensation_evaluation}\n\n"
        f"CAREER GROWTH:\n{state.growth_evaluation}\n\n"
        f"WORKLIFE BALANCE:\n{state.worklife_evaluation}\n\n"
        f"Decide: Can the user accept or negotiate the offer"
        f"Recommend accepting when the overall offer is sufficiently aligned with the user's expectations and priorities."
        f"Recommend negotiating when one or more important aspects of the offer need improvement "
        f"and may reasonably be addressed through negotiation."
        f"Reply STRICTLY in this JSON format (no other text):\n"
        f'{{"negotiation": true/false, "reason": "Explain why this decision was selected shortly"}}'
    )
    try:
        result = json.loads(response.content)
        needs_negotiate = result["negotiation"]
        reason = result["reason"]
    except (json.JSONDecodeError, KeyError):
        needs_negotiate = False
        reason = "Could not parse decision, defaulting to quick practice."

    return {
        "needs_negotiation": needs_negotiate,
        "decision_reason": reason,
        "messages": [f"[decide_accept_or_negotiate] accept_negotiate={needs_negotiate}"]
    }


def offer_acceptance_summary(state: OfferEvaluatorState) -> dict:
    response = llm.invoke(
        f"You are a Job Offer Acceptance Advisor. User's Job Offer and current situation: '{state.job_offer}'.\n\n"
        f"Based on these specialist suggestions, create a professional job offer acceptance summary."
        f"COMPENSATION:\n{state.compensation_evaluation}\n\n"
        f"CAREER GROWTH:\n{state.growth_evaluation}\n\n"
        f"WORKLIFE BALANCE:\n{state.worklife_evaluation}\n\n"
        f"Summarize why the offer is suitable for the user."
        f"Highlight the strongest benefits of accepting the offer."
        f"Explain how the opportunity aligns with the user's career goals."
        f"Mention any minor concerns that the user should clarify before accepting."
        f"Provide practical next steps, such as reviewing the written offer, confirming the joining date, and checking employment terms."
        f"Return the summary of the Offer"
    )
    return {
        "final_suggestion": f"OFFER ACCEPTANCE SUMMARY\n{'='*45}\n{response.content}",
        "messages": [f"[offer_acceptance_summary] Generated Offer Acceptance Summary"]
    }


def offer_negotiation_plan(state: OfferEvaluatorState) -> dict:
    response = llm.invoke(
        f"You are a Job Offer Negotiation Advisor. User's Job Offer and current situation: '{state.job_offer}'.\n\n"
        f"Based on these specialist suggestions, prepare a a strategy to help the user negotiate better terms with the employer"
        f"COMPENSATION:\n{state.compensation_evaluation}\n\n"
        f"CAREER GROWTH:\n{state.growth_evaluation}\n\n"
        f"WORKLIFE BALANCE:\n{state.worklife_evaluation}\n\n"
        f"Identify the most important areas that the user should negotiate."
        f"Prioritize negotiation points based on the user's expectations."
        f"Suggest reasonable negotiation requests."
        f"Explain how the user can communicate these requests professionally."
        f"Maintain a positive and professional tone."
        f"Return A professional negotiation email to HR."
    )
    return {
        "final_suggestion": f"OFFER NEGOTIATION PLAN\n{'='*45}\n{response.content}",
        "messages": [f"[offer_negotiation_plan] Generated Offer Negotiation Plan"]
    }


def route_after_decision(state: OfferEvaluatorState) -> str:
    if state.needs_negotiation:
        return "negotiate"
    else:
        return "accept"


graph = StateGraph(OfferEvaluatorState)

graph.add_node("understand_offer_situation", understand_offer_situation)
graph.add_node("evaluate_compensation", evaluate_compensation)
graph.add_node("evaluate_growth_potential", evaluate_growth_potential)
graph.add_node("evaluate_work_life_fit", evaluate_work_life_fit)
graph.add_node("decide_accept_or_negotiate", decide_accept_or_negotiate)
graph.add_node("offer_acceptance_summary", offer_acceptance_summary)
graph.add_node("offer_negotiation_plan", offer_negotiation_plan)

graph.add_edge(START, "understand_offer_situation")

graph.add_edge("understand_offer_situation", "evaluate_compensation")
graph.add_edge("understand_offer_situation", "evaluate_growth_potential")
graph.add_edge("understand_offer_situation", "evaluate_work_life_fit")

graph.add_edge("evaluate_compensation", "decide_accept_or_negotiate")
graph.add_edge("evaluate_growth_potential", "decide_accept_or_negotiate")
graph.add_edge("evaluate_work_life_fit", "decide_accept_or_negotiate")

graph.add_conditional_edges(
    "decide_accept_or_negotiate",
    route_after_decision,
    {
        "accept": "offer_acceptance_summary",
        "negotiate": "offer_negotiation_plan",
    }
)

graph.add_edge("offer_acceptance_summary", END)
graph.add_edge("offer_negotiation_plan", END)

app = graph.compile()


def run_job_offer_evaluator(offer: str):
    print("=" * 55)
    print("  JOB OFFER EVALUATOR")
    print(f"  Job Offer: \"{offer}\"")
    print("=" * 55)

    result = app.invoke({
        "job_offer": offer,
        "messages": [],
    })

    print("\n" + "=" * 55)
    print("  OFFER ACCEPTANCE OR NEGOTIATION")
    print("=" * 55)
    print(f"\n{result['final_suggestion']}")

    print("\n" + "-" * 55)
    print("  MESSAGE LOG")
    print("-" * 55)
    for msg in result["messages"]:
        print(f"  {msg}")

    return result


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  JOB OFFER EVALUATOR")
    print("=" * 55)
    print("\n  Describe the Job Offer and your current situation.")
    print("  I'll suggest you whether to accept or negotiate the offer.")
    print("  Type 'quit' to exit.\n")

    while True:
        feeling = input("  Job Offer and your current situation? > ").strip()

        if feeling.lower() in ("quit", "exit", "q"):
            print("\n  Take care of yourself. Goodbye!\n")
            break

        if not feeling:
            continue

        run_job_offer_evaluator(feeling)
        print("\n")
