import os
import json
import traceback
import psycopg2
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

# ---------- Load environment ----------
load_dotenv()

DB_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "port": os.getenv("DB_PORT"),
    "database": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASS")
}

# ---------- FastAPI setup ----------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ---------- PostgreSQL connection ----------
def get_db_connection():
    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = True
    return conn

# ---------- Document loading ----------
text_loader = TextLoader("TMM.txt", encoding="utf-8")
text_docs = text_loader.load()
pdf_loader = PyPDFLoader("faq.pdf")
pdf_docs = pdf_loader.load()
docs = text_docs + pdf_docs

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = text_splitter.split_documents(docs)

# ---------- Embeddings ----------
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# ---------- LLM ----------
llm = ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model="llama-3.1-8b-instant")

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant.\n"
     "Use ONLY the context below if relevant:\n\n{context}\n\n"
     "Otherwise, answer naturally."),
    MessagesPlaceholder("history"),
    ("user", "{question}")
])
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

# ---------- Default Questions ----------
DEFAULT_QUESTIONS = [
    "concerns related to signin/signup?",
    "concerns related to homepage?",
    "concerns related to profile details page?",
    "concerns related to activity page?",
    "concerns related to chat page?",
    "concerns related to payment?"
]

# ---------- Pydantic Models ----------
class ChatRequest(BaseModel):
    user_id: str
    user_name: str
    message: str

class QuestionsResponse(BaseModel):
    questions: List[str]

# ---------- Default Questions Endpoint ----------
@app.get("/default-questions", response_model=QuestionsResponse)
def default_questions():
    return {"questions": DEFAULT_QUESTIONS}

# ---------- Chat Endpoint ----------
@app.post("/chat")
def chat(req: ChatRequest):
    user_id = req.user_id.strip()
    user_name = req.user_name.strip()
    user_message = req.message.strip()

    if not user_id or not user_message:
        raise HTTPException(status_code=400, detail="Missing user_id or message")

    conn = get_db_connection()
    cur = conn.cursor()

    try:
        # --- Ensure user exists ---
        cur.execute("SELECT id FROM users WHERE user_id = %s", (user_id,))
        if not cur.fetchone():
            cur.execute("INSERT INTO users (user_id, user_name) VALUES (%s, %s)", (user_id, user_name))

        # --- Load chat history ---
        cur.execute("""
            SELECT role, content FROM chat_history
            WHERE session_id = %s
            ORDER BY created_at ASC
        """, (user_id,))
        history_rows = cur.fetchall()
        chat_history = [{"role": r, "content": c} for r, c in history_rows]

        # --- Special load-history only ---
        if user_message == "__load_history__":
            return {"reply": "", "history": chat_history}

        # --- Generate response using RAG ---
        docs_result = retriever.get_relevant_documents(user_message)
        context = "\n\n".join([doc.page_content for doc in docs_result])

        reply_text = chain.invoke({
            "context": context,
            "history": chat_history,
            "question": user_message
        })

        # --- Save messages ---
        cur.execute(
            "INSERT INTO chat_history (session_id, role, content) VALUES (%s,%s,%s)",
            (user_id, "user", user_message)
        )
        cur.execute(
            "INSERT INTO chat_history (session_id, role, content) VALUES (%s,%s,%s)",
            (user_id, "assistant", reply_text)
        )

        # Prepend greeting if first message
        if len(chat_history) == 0:
            reply_text = f"Hi {user_name}! 👋\n{reply_text}"

        return {
            "reply": reply_text,
            "history": chat_history + [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": reply_text}
            ]
        }

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        cur.close()
        conn.close()
