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

result = model.invoke([{"role": "user", "content": "What is the capital of India"}])

print(result.content)

