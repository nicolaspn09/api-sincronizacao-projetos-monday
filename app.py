import os
import streamlit as st
from dotenv import load_dotenv, find_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import PromptTemplate

# Carrega ambiente
script_dir = os.path.dirname(os.path.abspath(__file__))
dotenv_path = find_dotenv(os.path.join(script_dir, '.env'))
load_dotenv(dotenv_path)

st.title("🤖 Chatbot de RPAs (RAG Pinecone)")

if not os.getenv("PINECONE_API_KEY") or not os.getenv("OPENAI_API_KEY"):
    st.error("Variáveis de ambiente ausentes no .env.")
    st.stop()

# Inicializa modelos e vetor
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
index_name = os.getenv("PINECONE_INDEX_NAME")

vectorstore = PineconeVectorStore(index_name=index_name, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 15}) 

# Prompt exigido pela sintaxe do LCEL
system_prompt = (
    "Você é um assistente técnico que informa o status de robôs baseando-se nos dados do Monday. "
    "Responda à pergunta do usuário utilizando EXCLUSIVAMENTE o contexto abaixo. "
    "Se o robô não estiver no contexto, diga que não encontrou. "
    "O 'grupo' representa a fase ou status atual da tarefa.\n\n"
    "Contexto recuperado:\n{context}"
)

prompt = PromptTemplate.from_template(system_prompt + "\n\nPergunta do usuário: {input}")
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# Interface de histórico de mensagens
if "mensagens" not in st.session_state:
    st.session_state.mensagens = []

for msg in st.session_state.mensagens:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

pergunta = st.chat_input("Ex: Onde está meu robô das CNDs?")

if pergunta:
    st.session_state.mensagens.append({"role": "user", "content": pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)
        
    with st.chat_message("assistant"):
        with st.spinner("Consultando banco de vetores..."):
            resposta = rag_chain.invoke({"input": pergunta})
            texto_resposta = resposta["answer"]
            
            st.markdown(texto_resposta)
            
            with st.expander("Metadados Recuperados do Pinecone (Debug)"):
                for doc in resposta["context"]:
                    st.write(f"- Tarefa: {doc.page_content} | Status: {doc.metadata.get('grupo')} | Quadro: {doc.metadata.get('board')}")
                    
    st.session_state.mensagens.append({"role": "assistant", "content": texto_resposta})