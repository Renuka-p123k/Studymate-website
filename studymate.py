from transformers import pipeline

qa_pipeline = pipeline(
    "question-answering",
    model="distilbert-base-cased-distilled-squad"
)

context = "Artificial Intelligence (AI) is the simulation of human intelligence in machines."
question = "What does AI stand for?"

result = qa_pipeline(question=question, context=context)
print(result)