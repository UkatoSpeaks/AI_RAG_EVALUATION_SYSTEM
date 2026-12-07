from dotenv import load_dotenv
from RAG1.file_reader import extract_paragraphs
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings


load_dotenv()


embeddings= HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vector_store=InMemoryVectorStore(embeddings)


from pathlib import Path
chunks=extract_paragraphs(Path(__file__).parent.parent / "pdfs" / "Penguins_ACL.pdf")
vector_store.add_texts(texts=chunks)
print(f"indexed {len(chunks)} chunks")

