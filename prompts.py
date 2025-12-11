from langchain_core.prompts import PromptTemplate

explain_prompt = PromptTemplate(
    input_variables=["topic"],
    template="Explain {topic} in simple words."
)
