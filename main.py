from langchain_core.messages import HumanMessage
from graph import graph

def chat():
    print("="*60)
    print("Supervisor Multi AI Agent")
    print("="*60)

    while True:
        query=input("\nYou : ")

        if query.lower()=="exit":
            break

        state={
            "messages":[HumanMessage(content=query)],
            "current_task":query,
            "research_data":"",
            "analysis":"",
            "final_report":"",
            "next_agent":"",
            "task_complete":False
        }

        result=graph.invoke(state)

        print("\n"+"="*60)
        print(result["final_report"])
        print("="*60)

if __name__=="__main__":
    chat()