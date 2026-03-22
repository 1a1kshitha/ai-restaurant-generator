from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

response = generator("Suggest one Indian restaurant name", max_length=20)

print("Restaurant Name:", response[0]['generated_text'])