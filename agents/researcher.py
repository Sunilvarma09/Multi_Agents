from langchain_core.messages import AIMessage, HumanMessage

from llm import llm


def researcher_agent(state):

    task = state["current_task"]

    prompt = f"""
You are an expert AI Researcher.

Research the topic below and provide a detailed response.

Topic:
{task}

Include:

1. Overview
2. Key Concepts
3. Recent Developments
4. Advantages
5. Challenges
6. Examples

Write in professional language.
"""

    response = llm.invoke(
        [HumanMessage(content=prompt)]
    )

    return {
        "messages": [
            AIMessage(content="Research Completed.")
        ],
        "research_data": response.content,
        "next_agent": "supervisor",
    }