from RAG1 import tools as tl
from RAG1.prompt import system_agent_prompt
from langchain_groq import ChatGroq
from RAG1.tools import collecting_info
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from RAG1.objects import Answer
from langchain.agents.structured_output import ToolStrategy
from langchain.agents.middleware import ModelRetryMiddleware
from groq import BadRequestError


llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0)


agent=create_agent(
    model=llm,
    tools=[collecting_info],
    system_prompt=system_agent_prompt,
    response_format=ToolStrategy(Answer),
    # Groq models sometimes emit a malformed tool call (400); a retry usually succeeds
    middleware=[ModelRetryMiddleware(max_retries=3, retry_on=(BadRequestError,), on_failure="error")],
)



def ask(question)->dict:
    """Answer the user's question about the pdf"""

    tl.last_retrieved_context=[]

    result=agent.invoke(
        {"messages":[HumanMessage(content=question)]}
    )

    structured_response=result["structured_response"]


    return{
        "answer":structured_response.answer,
        "context":structured_response.context
    }



if __name__ == "__main__":
    print(ask("what is the diet of penguins"))