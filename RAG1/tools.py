from RAG1.indexing import vector_store
from langchain.tools import tool


last_retrieved_context=[]


@tool
def collecting_info(query:str)->str:
    """
    Search the PDF knowledge base and return relevant information
    for the user's question
    """
    global last_retrieved_context # can be accessed anywhere

    docs=vector_store.similarity_search(query,k=3)   

    last_retrieved_context=[doc.page_content for doc in docs]

    return "\n\n".join(last_retrieved_context)