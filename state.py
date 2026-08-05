from typing import Annotated, Optional
from typing_extensions import TypedDict

from langgraph.graph.message import add_messages


class SupervisorState(TypedDict):

    messages: Annotated[list, add_messages]

    current_task: Optional[str]

    research_data: Optional[str]

    analysis: Optional[str]

    final_report: Optional[str]

    next_agent: Optional[str]

    task_complete: bool