
from utils.llm import get_llm
from prompts import explain_prompt
from langchain_core.chains import LLMChain
def explain_topic(topic: str):
    llm = get_llm()
    chain = LLMChain(llm=llm, prompt=explain_prompt)
    return chain.run(topic=topic)
