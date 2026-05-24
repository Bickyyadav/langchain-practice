from langchain_core.runnables import RunnableParallel,RunnableSequence,RunnablePassthrough,RunnableLambda,RunnableBranch
from langchain_fireworks import ChatFireworks
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatFireworks(
    model="accounts/fireworks/models/qwen3p6-plus",
    system_prompt="You are a helpful assistant",
)

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Summarize the following text \n {text}',
    input_variables=['text']
)


report_gen_chain=RunnableSequence(prompt1|model|parser)
branch_chain=RunnableBranch(
    (lambda x: len(x.split())>300, prompt2 | model | parser),
    RunnablePassthrough()
)

final_chain=RunnableSequence(
    report_gen_chain|branch_chain
)

result = final_chain.invoke({"topic": "AI"})

print(result)
