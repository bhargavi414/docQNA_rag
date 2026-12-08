
import os
import gradio as gr
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

# Initialize models once
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0
)

# Store the RAG chain for the uploaded document
rag_chain = None


def process_document(file):
    global rag_chain

    if file is None:
        return "Please upload a PDF first."

    try:
        # Load PDF
        loader = PyPDFLoader(file)
        document = loader.load()

        if not document:
            return "The PDF contains no readable text."

        # Split into chunks
        chunker = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = chunker.split_documents(document)

        # Create vector database
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        # Create retriever
        retriever = vector_db.as_retriever(
            search_kwargs={"k": 2}
        )

        # Prompt
        template = """
        Use the following retrieved context to answer the question.
        If you don't know the answer, say that you don't know.
        Use three sentences maximum.

        Context: {context}

        Question: {question}

        Answer:
        """

        prompt = PromptTemplate.from_template(template)

        def format_docs(docs):
            return "\n\n".join(
                doc.page_content for doc in docs
            )

        # Build RAG chain
        rag_chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
        )

        return f"Document processed successfully! {len(chunks)} chunks created."

    except Exception as e:
        return f"Error processing document: {str(e)}"


def chat(message, history):
    global rag_chain

    if rag_chain is None:
        return "Please upload and process a document first."

    if not message.strip():
        return "Please enter a question."

    try:
        response = rag_chain.invoke(message)

        if isinstance(response.content, list):
            answer = response.content[0]["text"]
        else:
            answer = response.content

        return answer

    except Exception as e:
        return f"Error: {str(e)}"


# Gradio UI
with gr.Blocks() as demo:

    gr.Markdown("# Document Q&A Chatbot")
    gr.Markdown(
        "Upload a PDF and ask questions about its contents."
    )

    with gr.Row():
        pdf_file = gr.File(
            label="Upload your PDF",
            file_types=[".pdf"],
            type="filepath"
        )

    process_btn = gr.Button("Process Document")
    status = gr.Textbox(
        label="Processing Status",
        interactive=False
    )

    process_btn.click(
        fn=process_document,
        inputs=pdf_file,
        outputs=status
    )

    chatbot = gr.ChatInterface(
        fn=chat,
        title="Chat with your document"
    )

demo.launch()
