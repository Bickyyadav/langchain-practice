from langchain_core.runnables import RunnableParallel,RunnableSequence,RunnablePassthrough,RunnableLambda
from langchain_fireworks import ChatFireworks
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatFireworks(
    model="accounts/fireworks/models/qwen3p6-plus",
    system_prompt="You are a helpful assistant",
)

def word_count(text):
    return len(text.split())

parser = StrOutputParser()
 
 # 1st prompt -> detailed report
prompt = PromptTemplate(
    template='Write a joke about {topic}',
    input_variables=['topic']
)

joke_gen_chain=RunnableSequence(prompt|model|parser)

parallel_chain=RunnableParallel({
    'joke': RunnablePassthrough(),
    'word_count': RunnableLambda(word_count)
})


final_chain = RunnableSequence(joke_gen_chain|parallel_chain)

result = final_chain.invoke({"topic": "AI"})

final_result = """{} \n word count - {}""".format(result['joke'], result['word_count'])

print(final_result)

final_chain.get_graph().print_ascii()