from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage,HumanMessage


chat_template=ChatPromptTemplate([
    SystemMessage(content="You are a helpful {domain} assistant"),
    HumanMessage(content="explain in simple words{query}"),

])

chat_template.invoke({"query": "What is the capital of India"})
