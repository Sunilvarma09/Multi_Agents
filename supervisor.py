from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate

from llm import llm


def create_supervisor():

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are an AI Supervisor.

You manage three AI agents.

1. Researcher
2. Analyst
3. Writer

Workflow:

Researcher
↓

Analyst
↓

Writer

If research is missing → researcher

If analysis is missing → analyst

If report is missing → writer

Otherwise return DONE.

Return ONLY

researcher

analyst

writer

DONE
""",
            ),
            ("human", "{task}"),
        ]
    )

    return prompt | llm


supervisor_chain = create_supervisor()


def supervisor_agent(state):

    task = state["messages"][-1].content

    has_research = bool(state.get("research_data"))

    has_analysis = bool(state.get("analysis"))

    has_report = bool(state.get("final_report"))

    response = supervisor_chain.invoke(
        {
            "task": task,
            "research": has_research,
            "analysis": has_analysis,
            "report": has_report,
        }
    )

    decision = response.content.lower()

    if has_report or "done" in decision:

        return {
            "messages": [AIMessage(content="Workflow Finished.")],
            "task_complete": True,
            "next_agent": "end",
        }

    if not has_research:

        return {
            "next_agent": "researcher",
            "current_task": task,
        }

    if not has_analysis:

        return {
            "next_agent": "analyst",
        }

    return {
        "next_agent": "writer",
    }