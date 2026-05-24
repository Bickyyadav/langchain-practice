import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Pro",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGING_FACE_API_KEY"),
)

model = ChatHuggingFace(llm=llm)

while True:
    user_input=input("you:")
    if user_input == "exit":
        break
    result = model.invoke([{"role": "user", "content": user_input}])
    print("AI:",result.content)    