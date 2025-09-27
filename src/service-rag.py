"""
GLPI RAG Service - API para consulta semântica em base de conhecimento

Este serviço utiliza dados sintéticos para demonstração.
Em produção, certifique-se de que os dados foram adequadamente anonimizados
e que todas as políticas de privacidade (LGPD/GDPR) foram aplicadas.
"""

import os
import json
from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np
import faiss

# ============================
# Configurações e Hyperparâmetros
# ============================

class Config:
    """Configurações do serviço RAG"""
    
    # Arquivos de dados
    DOCS_FILE = os.path.join('..', 'data', 'docs_sample.pkl')
    INDEX_FILE = os.path.join('..', 'data', 'faiss_sample.index')
    CONFIG_FILE = os.path.join('..', 'data', 'embedding_config.json')
    
    # Hyperparâmetros de busca
    DEFAULT_K = 5  # Número padrão de resultados
    MAX_K = 20     # Número máximo de resultados
    MIN_SIMILARITY_SCORE = 0.0  # Score mínimo de similaridade
    
    # Modelo de embedding
    EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
    
    # Configurações de resposta
    INCLUDE_SIMILARITY_SCORES = True
    INCLUDE_DOCUMENT_METADATA = True
    
    @classmethod
    def load_embedding_config(cls):
        """Carrega configuração dos embeddings se disponível"""
        try:
            if os.path.exists(cls.CONFIG_FILE):
                with open(cls.CONFIG_FILE, 'r') as f:
                    config = json.load(f)
                    cls.EMBEDDING_MODEL = config.get('embedding_model', cls.EMBEDDING_MODEL)
                    print(f"✅ Configuração carregada: {cls.EMBEDDING_MODEL}")
        except Exception as e:
            print(f"⚠️  Erro ao carregar configuração: {e}")

# ============================
# Inicialização do serviço
# ============================

print("🚀 Iniciando GLPI RAG Service...")

# Carrega configurações
Config.load_embedding_config()

# Verifica se arquivos existem
if not os.path.exists(Config.DOCS_FILE):
    print(f"❌ Arquivo não encontrado: {Config.DOCS_FILE}")
    print("Execute primeiro os notebooks para gerar os dados!")
    exit(1)

if not os.path.exists(Config.INDEX_FILE):
    print(f"❌ Arquivo não encontrado: {Config.INDEX_FILE}")
    print("Execute primeiro os notebooks para gerar o índice!")
    exit(1)

try:
    # Carrega DataFrame com os documentos
    print("📚 Carregando documentos...")
    df = pd.read_pickle(Config.DOCS_FILE)
    print(f"✅ {len(df)} documentos carregados")
    
    # Carrega índice FAISS
    print("🔍 Carregando índice FAISS...")
    index = faiss.read_index(Config.INDEX_FILE)
    print(f"✅ Índice carregado com {index.ntotal} vetores")
    
    # Carrega modelo de embedding
    print(f"🧠 Carregando modelo: {Config.EMBEDDING_MODEL}")
    model = SentenceTransformer(Config.EMBEDDING_MODEL)
    print("✅ Modelo carregado")
    
except Exception as e:
    print(f"❌ Erro na inicialização: {e}")
    exit(1)

# ============================
# Funções de busca
# ============================

def buscar_documentos(consulta, top_k=Config.DEFAULT_K, min_score=Config.MIN_SIMILARITY_SCORE):
    """
    Busca documentos similares à consulta
    
    Args:
        consulta (str): Texto da consulta
        top_k (int): Número de resultados a retornar
        min_score (float): Score mínimo de similaridade
    
    Returns:
        list: Lista de documentos relevantes com scores
    """
    try:
        # Validações
        if not consulta or not consulta.strip():
            raise ValueError("Consulta não pode ser vazia")
        
        if top_k > Config.MAX_K:
            top_k = Config.MAX_K
        
        # Gera embedding da consulta
        query_embedding = model.encode([consulta])
        
        # Busca no índice FAISS
        distances, indices = index.search(
            query_embedding.astype('float32'), 
            top_k
        )
        
        resultados = []
        
        for i, (idx, distance) in enumerate(zip(indices[0], distances[0])):
            # Calcula score de similaridade (1 - distance normalizada)
            # Para L2 distance, convertemos para similaridade
            similarity_score = max(0, 1.0 - (distance / 2.0))
            
            # Filtra por score mínimo
            if similarity_score < min_score:
                continue
                
            documento = df.iloc[idx].copy()
            
            resultado = {
                "rank": i + 1,
                "similarity_score": round(float(similarity_score), 4),
                "distance": round(float(distance), 4),
                "source": documento["source"],
                "category": documento["category"],
                "text": documento["text"]
            }
            
            # Adiciona metadados se configurado
            if Config.INCLUDE_DOCUMENT_METADATA:
                resultado.update({
                    "document_id": int(documento["id"]),
                    "embedding_index": int(documento.get("embedding_index", idx))
                })
            
            resultados.append(resultado)
        
        return resultados
        
    except Exception as e:
        raise Exception(f"Erro na busca: {str(e)}")

def obter_estatisticas():
    """Retorna estatísticas do sistema"""
    try:
        stats = {
            "total_documents": len(df),
            "index_vectors": int(index.ntotal),
            "embedding_model": Config.EMBEDDING_MODEL,
            "sources": df['source'].value_counts().to_dict(),
            "categories": df['category'].nunique(),
            "hyperparameters": {
                "default_k": Config.DEFAULT_K,
                "max_k": Config.MAX_K,
                "min_similarity_score": Config.MIN_SIMILARITY_SCORE,
                "include_similarity_scores": Config.INCLUDE_SIMILARITY_SCORES,
                "include_document_metadata": Config.INCLUDE_DOCUMENT_METADATA
            }
        }
        return stats
    except Exception as e:
        raise Exception(f"Erro ao obter estatísticas: {str(e)}")

# ============================
# API Flask
# ============================

app = Flask(__name__)

@app.route("/")
def health_check():
    """Endpoint de verificação de saúde"""
    return jsonify({
        "status": "online",
        "service": "GLPI RAG API",
        "version": "1.0.0",
        "description": "API para consulta semântica em base de conhecimento GLPI",
        "endpoints": {
            "/": "Health check",
            "/consulta": "POST - Consulta semântica",
            "/stats": "GET - Estatísticas do sistema"
        },
        "note": "⚠️ Esta API utiliza dados sintéticos para demonstração"
    })

@app.route("/stats")
def estatisticas():
    """Endpoint para obter estatísticas do sistema"""
    try:
        stats = obter_estatisticas()
        return jsonify(stats)
    except Exception as e:
        return jsonify({"erro": str(e)}), 500

@app.route("/consulta", methods=["POST"])
def consulta():
    """
    Endpoint principal para consultas semânticas
    
    Body JSON:
    {
        "pergunta": "texto da consulta",
        "top_k": 5,  # opcional
        "min_score": 0.0  # opcional
    }
    """
    try:

        # Metricas de tempo de execucao
        import time, datetime
        start_time = time.time()

        # Valida request
        if not request.json:
            return jsonify({"erro": "Request deve conter JSON"}), 400
        
        pergunta = request.json.get("pergunta", "").strip()
        if not pergunta:
            return jsonify({"erro": "Campo 'pergunta' é obrigatório e não pode ser vazio"}), 400
        
        # Hyperparâmetros opcionais
        top_k = request.json.get("top_k", Config.DEFAULT_K)
        min_score = request.json.get("min_score", Config.MIN_SIMILARITY_SCORE)
        
        # Validações
        try:
            top_k = int(top_k)
            min_score = float(min_score)
        except (ValueError, TypeError):
            return jsonify({"erro": "Parâmetros 'top_k' e 'min_score' devem ser numéricos"}), 400
        
        if top_k <= 0:
            return jsonify({"erro": "Parâmetro 'top_k' deve ser maior que zero"}), 400
        
        if not (0 <= min_score <= 1):
            return jsonify({"erro": "Parâmetro 'min_score' deve estar entre 0 e 1"}), 400
        
        # Realiza busca
        resultados = buscar_documentos(pergunta, top_k, min_score)
        
        # Prepara resposta
        resposta = {
            "query": pergunta,
            "total_results": len(resultados),
            "parameters": {
                "top_k": top_k,
                "min_score": min_score
            },
            "results": resultados
        }
        
        # Calcula duração
        duration_ms = (time.time() - start_time) * 1000

        # Cria entrada de log
        log_entry = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "query": pergunta,
            "top_k": top_k,
            "min_score": min_score,
            "duration_ms": round(duration_ms, 2),
            "total_results": len(resultados),
            "scores": [r["similarity_score"] for r in resultados],
            "i_dont_know": len(resultados) == 0,
            "accepted": False  # pode ser atualizado via outro fluxo
        }

        # Grava log JSONL
        os.makedirs("logs", exist_ok=True)
        with open("logs/service.log.jsonl", "a") as f:
            f.write(json.dumps(log_entry) + "\n")

        return jsonify(resposta)
        
    except Exception as e:
        return jsonify({"erro": str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({"erro": "Endpoint não encontrado"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"erro": "Erro interno do servidor"}), 500

# ============================
# Execução do serviço
# ============================

if __name__ == "__main__":
    print("\n" + "="*50)
    print("🎯 GLPI RAG Service iniciado com sucesso!")
    print(f"📊 Documentos indexados: {len(df)}")
    print(f"🧠 Modelo: {Config.EMBEDDING_MODEL}")
    print(f"🔧 Hyperparâmetros configurados:")
    print(f"   - Top-K padrão: {Config.DEFAULT_K}")
    print(f"   - Top-K máximo: {Config.MAX_K}")
    print(f"   - Score mínimo: {Config.MIN_SIMILARITY_SCORE}")
    print("="*50)
    print("\n🚀 Servidor rodando em http://localhost:5005")
    print("📖 Acesse http://localhost:5005 para ver os endpoints disponíveis")
    print("\nExemplo de teste:")
    print("curl -X POST http://localhost:5005/consulta \\")
    print('  -H "Content-Type: application/json" \\')
    print('  -d \'{"pergunta": "problema com login", "top_k": 3}\'')
    print()
    
    app.run(
        host='0.0.0.0',
        port=5005, 
        debug=False  # Desabilitado para produção
    )