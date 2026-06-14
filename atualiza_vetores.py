import os
import requests
from dotenv import load_dotenv, find_dotenv
from pinecone import Pinecone
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document

def buscar_itens_do_quadro_paginado(board_id, api_key):
    url = "https://api.monday.com/v2"
    headers = {
        "Authorization": api_key,
        "Content-Type": "application/json",
        "API-Version": "2023-10"
    }

    todos_itens = []
    cursor = None
    board_name = "Desconhecido"

    while True:
        # A query agora pede column_values para pegarmos o Status
        if not cursor:
            query = f"""
            query {{
              boards(ids: [{board_id}]) {{
                name
                items_page(limit: 500) {{
                  cursor
                  items {{ 
                    id 
                    name 
                    group {{ title }} 
                    column_values {{ column {{ title }} text }}
                  }}
                }}
              }}
            }}
            """
        else:
            query = f"""
            query {{
              next_items_page(limit: 500, cursor: "{cursor}") {{
                cursor
                items {{
                  id 
                  name 
                  group {{ title }} 
                  column_values {{ column {{ title }} text }}
                }}
              }}
            }}
            """

        response = requests.post(url, headers=headers, json={"query": query})
        response.raise_for_status()
        dados = response.json()

        if 'errors' in dados:
            raise Exception(f"Erro na API do Monday (Quadro {board_id}): {dados['errors']}")

        if not cursor:
            board_data = dados['data']['boards'][0]
            board_name = board_data.get('name', 'Desconhecido')
            items_page = board_data.get('items_page', {})
        else:
            items_page = dados['data'].get('next_items_page', {})

        if not items_page:
            break

        for item in items_page.get('items', []):
            if not item.get('name'):
                continue
            
            grupo = item.get('group')
            
            # Varre as colunas do item para encontrar a coluna chamada "Status"
            status_tarefa = "Sem Status"
            for col in item.get('column_values', []):
                if col.get('column') and col['column'].get('title') == 'Status':
                    status_tarefa = col.get('text')
                    if not status_tarefa:
                        status_tarefa = "Sem Status"
                    break

            todos_itens.append({
                "board": board_name,
                "grupo": grupo.get('title') if grupo else "Sem Grupo",
                "status_coluna": status_tarefa,
                "item_id": item['id'],
                "name": item['name']
            })

        cursor = items_page.get('cursor')
        if not cursor:
            break

    return todos_itens


def sincronizar_monday_pinecone():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dotenv_path = find_dotenv(os.path.join(script_dir, '.env'))
    load_dotenv(dotenv_path)
    
    MONDAY_API_KEY = os.getenv("MONDAY_API_KEY")
    PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    
    if not all([MONDAY_API_KEY, PINECONE_INDEX_NAME, PINECONE_API_KEY]):
        raise ValueError("Variáveis de ambiente ausentes no .env.")
    
    pc = Pinecone(api_key=PINECONE_API_KEY)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    BOARD_IDS = [4859790701, 18075011943, 18403353846, 10012172580, 7239324900]
    documentos = []
    ids_documentos = []

    print("Iniciando extração dos quadros do Monday...")
    
    for board_id in BOARD_IDS:
        print(f"Buscando dados do quadro ID: {board_id}...")
        itens_quadro = buscar_itens_do_quadro_paginado(board_id, MONDAY_API_KEY)
        
        for item in itens_quadro:
            # Adiciona o status_coluna no metadado que vai para o banco vetorial
            metadados = {
                "board": item['board'],
                "grupo": item['grupo'],
                "status_coluna": item['status_coluna'],
                "item_id": item['item_id']
            }
            documentos.append(Document(page_content=item['name'], metadata=metadados))
            ids_documentos.append(str(item['item_id']))
                
    if documentos:
        print(f"Enviando {len(documentos)} registros para o Pinecone...")
        vectorstore = PineconeVectorStore(index_name=PINECONE_INDEX_NAME, embedding=embeddings)
        
        tamanho_lote = 100
        for i in range(0, len(documentos), tamanho_lote):
            lote_docs = documentos[i:i + tamanho_lote]
            lote_ids = ids_documentos[i:i + tamanho_lote]
            vectorstore.add_documents(documents=lote_docs, ids=lote_ids)
            print(f"Lote enviado: {i + len(lote_docs)}/{len(documentos)}")
            
        print("Sincronização concluída com sucesso.")
    else:
        print("Nenhum dado encontrado nos quadros.")


if __name__ == "__main__":
    sincronizar_monday_pinecone()