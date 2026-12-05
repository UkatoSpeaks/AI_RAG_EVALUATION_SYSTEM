from pydantic import BaseModel, Field


class Answer(BaseModel):
    answer: str = Field(description="The answer to the user's question, based only on the retrieved PDF text")
    context: list[str] = Field(description="The retrieved passages the answer is based on")