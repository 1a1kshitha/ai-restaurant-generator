from transformers import pipeline
from langchain.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SequentialChain

# Load model with better settings
pipe = pipeline(
    "text-generation",
    model="distilgpt2",
    max_new_tokens=50,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.95
)

llm = HuggingFacePipeline(pipeline=pipe)

# ---- Chain 1: Restaurant Name ----
prompt_name = PromptTemplate(
    input_variables=["cuisine"],
    template="Only give ONE short and catchy {cuisine} restaurant name:"
)

chain_name = LLMChain(llm=llm, prompt=prompt_name, output_key="restaurant_name")

# ---- Chain 2: Menu Items ----
prompt_menu = PromptTemplate(
    input_variables=["restaurant_name"],
    template="Give exactly 5 food items for {restaurant_name} as a comma-separated list:"
)

chain_menu = LLMChain(llm=llm, prompt=prompt_menu, output_key="menu_items")

# ---- Combine ----
final_chain = SequentialChain(
    chains=[chain_name, chain_menu],
    input_variables=["cuisine"],
    output_variables=["restaurant_name", "menu_items"]
)

# Run
result = final_chain({"cuisine": "Indian"})

# Clean output
name = result["restaurant_name"].split("\n")[0].strip()
menu = result["menu_items"].split("\n")[0].strip()

print("Restaurant Name:", name)
print("Menu Items:", menu)