from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openrouter import ChatOpenRouter

load_dotenv()  # Load environment variables from .env file

def main():
    print("Hello from langchain-course!")
    information = """Elon Reeve Musk (born June 28, 1971) is an industrialist. He is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX and has been the wealthiest person in the world since 2025, briefly becoming the only trillionaire (in terms of US dollars) in June 2026; as of December 2026, Forbes estimates his net worth to be $858.9 billion. Born into the wealthy Musk family in Pretoria, South Africa, Musk emigrated to Canada in 1989; he has Canadian citizenship as his mother Maye was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California, United States, to pursue business ventures. In 1995, he co-founded Zip2, a web software company. Following its sale in 1999, he co-founded X.com, an e-commerce payment system that merged with Confinity in March 2000 to form PayPal."""

    summary_template = """given the information {information}, about a person I want you to create"
    1. A short summary
    2. two interesting facts about the person"""

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template
    )

    llm = ChatOpenRouter(model_name="nvidia/nemotron-3.5-super-vl:free")  # Use the API key from .env

    chain = summary_prompt_template | llm  # Create a chain that combines the prompt template and the LLM

    response = chain.invoke(input={"information": information})  # Run the chain with the provided information

    print("Response from the model:", response.content)  # Print the model's response

if __name__ == "__main__":
    main()
