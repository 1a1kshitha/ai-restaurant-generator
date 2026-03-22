import streamlit as st
from transformers import pipeline
from langchain.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SequentialChain

# ---- Load model ----
pipe = pipeline(
    "text-generation",
    model="distilgpt2",
    max_new_tokens=60,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.95
)

llm = HuggingFacePipeline(pipeline=pipe)

# ---- Chain 1: Restaurant Name ----
prompt_name = PromptTemplate(
    input_variables=["cuisine"],
    template="Give ONLY one short and catchy {cuisine} restaurant name:"
)

chain_name = LLMChain(
    llm=llm,
    prompt=prompt_name,
    output_key="restaurant_name"
)

# ---- Chain 2: Menu Items ----
prompt_menu = PromptTemplate(
    input_variables=["restaurant_name"],
    template="List exactly 5 popular dishes from {restaurant_name}, separated by commas:"
)

chain_menu = LLMChain(
    llm=llm,
    prompt=prompt_menu,
    output_key="menu_items"
)

# ---- Sequential Chain ----
final_chain = SequentialChain(
    chains=[chain_name, chain_menu],
    input_variables=["cuisine"],
    output_variables=["restaurant_name", "menu_items"]
)

# ---- UI ----
st.set_page_config(page_title="AI Restaurant Generator", page_icon="🍽️")

st.title("🍽️ AI Restaurant Generator")

cuisine = st.text_input("Enter Cuisine (e.g., Indian, Chinese, Italian):")

if st.button("Generate"):
    if cuisine:
        result = final_chain({"cuisine": cuisine})

        # ---- Clean Restaurant Name ----
        name = result["restaurant_name"].split("\n")[0].strip()

        # ---- Clean Menu Items ----
        menu_raw = result["menu_items"]

        # Split by comma
        menu_list = menu_raw.split(",")

        # Clean and limit to 5 items
        menu_items = [item.strip() for item in menu_list if item.strip()][:5]

        # ---- Display ----
        st.subheader("🏪 Restaurant Name")
        st.write(name)

        st.subheader("📋 Menu Items")

        if menu_items:
            for item in menu_items:
                st.write("•", item)
        else:
            st.write("⚠️ Could not generate menu items properly. Try again.")

    else:
        st.warning("Please enter a cuisine type!")