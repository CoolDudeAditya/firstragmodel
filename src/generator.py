import os
from langchain_google_genai import ChatGoogleGenerativeAI

def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.2,
    )

def generate_answer(question, documents):
    context = "\n\n".join(
        document.page_content
        for document in documents
    )
    prompt = f"""You are a helpful AI assistant.
Answer the user's question using ONLY the context provided below.
If the answer is not available in the context, say: "I could not find this information in the document."

Context:
{context}

Question:
{question}

Answer:"""
    llm = get_llm()
    response = llm.invoke(prompt)
    return response.content