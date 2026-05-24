from langchain.agents import create_agent
from langchain_fireworks import ChatFireworks
from dotenv import load_dotenv

load_dotenv()

model = ChatFireworks(
    model="accounts/fireworks/models/qwen3p6-plus",
    # system_prompt="You are a helpful assistant",
    temperature=0,
)



result = model.invoke(
     [{"role": "user", "content": "What's the population of india?"}]
)


print(result.content)





