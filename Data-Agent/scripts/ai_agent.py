import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_openai import OpenAI
from langgraph.graph import StateGraph, END
from pydantic import BaseModel

# Load .env from the project root
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

openai_api_key = os.getenv("OPENAI_API_KEY")

if not openai_api_key:
    raise ValueError(
        f"❌ OPENAI_API_KEY is missing.\n"
        f"Expected .env at: {env_path}"
    )

# Initialize the LLM
llm = OpenAI(
    openai_api_key=openai_api_key,
    temperature=0
)


class CleaningState(BaseModel):
    input_text: str
    structured_response: str = ""


class AIAgent:
    def __init__(self):
        self.graph = self.create_graph()

    def create_graph(self):
        graph = StateGraph(CleaningState)

        def agent_logic(state: CleaningState):
            response = llm.invoke(state.input_text)

            return CleaningState(
                input_text=state.input_text,
                structured_response=response
            )

        graph.add_node("cleaning_agent", agent_logic)
        graph.set_entry_point("cleaning_agent")
        graph.add_edge("cleaning_agent", END)

        return graph.compile()

    def process_data(self, df, batch_size=20):
        cleaned_responses = []

        for i in range(0, len(df), batch_size):
            df_batch = df.iloc[i:i + batch_size]

            prompt = f"""
You are an AI Data Cleaning Agent.

Analyze the following dataset:

{df_batch.to_string()}

Tasks:
1. Identify missing values.
2. Suggest the best imputation strategy (mean, median, mode).
3. Remove duplicate rows.
4. Correct inconsistent text formatting.
5. Return the cleaned data in a structured format.
"""

            state = CleaningState(
                input_text=prompt,
                structured_response=""
            )

            response = self.graph.invoke(state)

            if isinstance(response, dict):
                response = CleaningState(**response)

            cleaned_responses.append(response.structured_response)

        return "\n".join(cleaned_responses)