from langchain_core.messages import AIMessage, HumanMessage

from llm import llm


def analyst_agent(state):

    research = state["research_data"]

    prompt = f"""
You are an AI Analyst.

Analyze the following research.

Research:

{research}

Generate:

1. Important Insights

2. Strengths

3. Weaknesses

4. Opportunities

5. Recommendations

Professional analysis only.
"""

    response = llm.invoke(
        [HumanMessage(content=prompt)]
    )

    return {
        "messages": [
            AIMessage(content="Analysis Completed.")
        ],
        "analysis": response.content,
        "next_agent": "supervisor",
    }