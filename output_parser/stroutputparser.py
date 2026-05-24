import os
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate


load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Pro",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGING_FACE_API_KEY"),
)

model = ChatHuggingFace(llm=llm)

template1=PromptTemplate( 
    template='Write a detailed report on {topic}',
    input_variables=['topic'])

# 2nd prompt -> summary
template2 = PromptTemplate(
    template='Write a 5 line summary on the following text. /n {text}',
    input_variables=['text']
)

prompt1=template1.invoke({"topic": "AI"})

print(prompt1)

result = model.invoke(prompt1)

print(result)

prompt2=template2.invoke({"text": result.content})

print(prompt2)

result = model.invoke(prompt2)

print(result)
