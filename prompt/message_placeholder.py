import os
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder

load_dotenv()

#chat template
chat_template=ChatPromptTemplate([
    {'role':'system','content':'You are a helpful assistant'},
    MessagesPlaceholder(variable_name="chat_history"),
    {'role':'user','content':'{query}'}
])

chat_history=[]

llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Pro",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGING_FACE_API_KEY"),
)

model = ChatHuggingFace(llm=llm)

#load chat history 
with open("chat_history.txt",'r') as f:
    chat_history.extend(f.read().split("\n"))


#create prompt
result=chat_template.invoke({"chat_history":chat_history,"query":"when i will get refund"})

answer=model.invoke(result)
print(answer.content)

#update chat history

