from pydantic import BaseModel, Field


class RagRequest(BaseModel):
    question: str = Field(
        min_length=1,
        description="The user's question about the products in stock.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="How many of the most similar products to retrieve and give the model as context.",
    )


class RagResponse(BaseModel):
    request_id: str = Field(
        description="Unique ID of this request. It also appears in the server logs, so you can trace a response."
    )
    answer: str = Field(
        description="The shopping assistant's answer, based only on the retrieved products."
    )
