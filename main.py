from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openrouter import ChatOpenRouter
from langchain_tavily import TavilySearch
# from tavily import TavilyClient

# tavily = TavilyClient()

# @tool
# def search(query: str) -> str:
#     """
#     Tool that searches the web
#     Args:
#         query (str): The search query.
#     Returns:
#         str: The search results.
#     """
#     print (f"Searching for {query}...")
#     # return "Tokyo weather is sunny"
#     return tavily.search(query=query)

llm = ChatOpenRouter(model="nvidia/nemotron-3.5-super-vl:free")
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)

def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages": [HumanMessage(content="search for 3 jobs on Linkedin in auckland which has langchain in details")]})
    print(result)


if __name__ == "__main__":
    main()
