import tools as tl
from prompt import system_agent_prompt
from langchain_groq import ChatGroq
from tools import collecting_info
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from objects import Answer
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



print(ask("what is the diet of penguins"))