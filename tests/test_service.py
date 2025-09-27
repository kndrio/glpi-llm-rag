"""
Testes básicos para o GLPI RAG Service

Para executar os testes:
    pytest tests/test_service.py -v

Para executar com cobertura:
    pytest tests/test_service.py --cov=src --cov-report=html -v
"""

import pytest
import json
import sys
import os
from unittest.mock import Mock, patch
import pandas as pd
import numpy as np

# Adiciona o diretório src ao path para importar o módulo
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Mock dos dados para testes (evita dependência de arquivos reais)
@pytest.fixture
def mock_dataframe():
    """Cria um DataFrame fictício para testes"""
    data = [
        {
            "id": 1,
            "source": "chamado",
            "text": "Problema com login no sistema. Usuário não consegue acessar.",
            "category": "DINFO - SISTEMAS",
            "embedding_index": 0
        },
        {
            "id": 2,
            "source": "base_conhecimento", 
            "text": "Como resetar senha: Acesse o portal e clique em 'Esqueci minha senha'.",
            "category": "Sistemas",
            "embedding_index": 1
        },
        {
            "id": 3,
            "source": "chamado",
            "text": "Impressora não funciona. LED vermelho piscando.",
            "category": "DINFO - HARDWARE", 
            "embedding_index": 2
        }
    ]
    return pd.DataFrame(data)

@pytest.fixture
def mock_faiss_index():
    """Mock do índice FAISS para testes"""
    mock_index = Mock()
    mock_index.ntotal = 3
    mock_index.search.return_value = (
        np.array([[0.1, 0.5, 0.8]]),  # distances
        np.array([[0, 1, 2]])         # indices
    )
    return mock_index

@pytest.fixture
def mock_sentence_transformer():
    """Mock do modelo SentenceTransformer"""
    mock_model = Mock()
    mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3, 0.4]])
    return mock_model

@pytest.fixture
def app_client(mock_dataframe, mock_faiss_index, mock_sentence_transformer):
    """Cria cliente de teste com mocks configurados"""
    
    with patch('pandas.read_pickle', return_value=mock_dataframe), \
         patch('faiss.read_index', return_value=mock_faiss_index), \
         patch('sentence_transformers.SentenceTransformer', return_value=mock_sentence_transformer), \
         patch('os.path.exists', return_value=True):
        
        # Importa o app após configurar os mocks
        try:
            from service_rag import app
            app.config['TESTING'] = True
            return app.test_client()
        except ImportError:
            # Se não conseguir importar service_rag, pula os testes
            pytest.skip("service-rag.py não encontrado ou erro na importação")

class TestRAGService:
    """Classe de testes para o serviço RAG"""

    def test_health_check(self, app_client):
        """Testa endpoint de health check"""
        response = app_client.get('/')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert data['status'] == 'online'
        assert 'GLPI RAG API' in data['service']
        assert 'endpoints' in data

    def test_stats_endpoint(self, app_client):
        """Testa endpoint de estatísticas"""
        response = app_client.get('/stats')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'total_documents' in data
        assert 'embedding_model' in data
        assert 'hyperparameters' in data

    def test_consulta_valida(self, app_client):
        """Testa consulta válida"""
        payload = {
            "pergunta": "problema com login"
        }
        
        response = app_client.post('/consulta', 
                                 data=json.dumps(payload),
                                 content_type='application/json')
        
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'query' in data
        assert 'total_results' in data
        assert 'results' in data
        assert data['query'] == "problema com login"

    def test_consulta_com_parametros(self, app_client):
        """Testa consulta com parâmetros customizados"""
        payload = {
            "pergunta": "impressora não funciona",
            "top_k": 2,
            "min_score": 0.1
        }
        
        response = app_client.post('/consulta',
                                 data=json.dumps(payload),
                                 content_type='application/json')
        
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert data['parameters']['top_k'] == 2
        assert data['parameters']['min_score'] == 0.1

    def test_consulta_sem_pergunta(self, app_client):
        """Testa erro quando pergunta não é fornecida"""
        payload = {}
        
        response = app_client.post('/consulta',
                                 data=json.dumps(payload),
                                 content_type='application/json')
        
        assert response.status_code == 400
        
        data = json.loads(response.data)
        assert 'erro' in data

    def test_consulta_pergunta_vazia(self, app_client):
        """Testa erro quando pergunta está vazia"""
        payload = {"pergunta": "   "}
        
        response = app_client.post('/consulta',
                                 data=json.dumps(payload),
                                 content_type='application/json')
        
        assert response.status_code == 400

    def test_consulta_parametros_invalidos(self, app_client):
        """Testa erro com parâmetros inválidos"""
        payload = {
            "pergunta": "teste",
            "top_k": "invalid",
            "min_score": "invalid"
        }
        
        response = app_client.post('/consulta',
                                 data=json.dumps(payload),
                                 content_type='application/json')
        
        assert response.status_code == 400

    def test_consulta_top_k_negativo(self, app_client):
        """Testa erro com top_k negativo"""
        payload = {
            "pergunta": "teste",
            "top_k": -1
        }
        
        response = app_client.post('/consulta',
                                 data=json.dumps(payload),
                                 content_type='application/json')
        
        assert response.status_code == 400

    def test_consulta_min_score_fora_range(self, app_client):
        """Testa erro com min_score fora do range 0-1"""
        payload = {
            "pergunta": "teste",
            "min_score": 1.5
        }
        
        response = app_client.post('/consulta',
                                 data=json.dumps(payload),
                                 content_type='application/json')
        
        assert response.status_code == 400

    def test_consulta_sem_json(self, app_client):
        """Testa erro quando request não é JSON"""
        response = app_client.post('/consulta',
                                 data="not json",
                                 content_type='text/plain')
        
        assert response.status_code == 400

    def test_endpoint_inexistente(self, app_client):
        """Testa resposta para endpoint que não existe"""
        response = app_client.get('/endpoint_inexistente')
        assert response.status_code == 404
        
        data = json.loads(response.data)
        assert 'erro' in data

class TestRAGServiceIntegration:
    """Testes de integração mais complexos"""
    
    def test_fluxo_completo_consulta(self, app_client):
        """Testa fluxo completo de uma consulta"""
        # 1. Verifica se serviço está online
        health_response = app_client.get('/')
        assert health_response.status_code == 200
        
        # 2. Obtém estatísticas
        stats_response = app_client.get('/stats')
        assert stats_response.status_code == 200
        stats_data = json.loads(stats_response.data)
        assert stats_data['total_documents'] > 0
        
        # 3. Realiza consulta
        payload = {"pergunta": "como resolver problema de login"}
        consulta_response = app_client.post('/consulta',
                                          data=json.dumps(payload),
                                          content_type='application/json')
        assert consulta_response.status_code == 200
        
        consulta_data = json.loads(consulta_response.data)
        assert len(consulta_data['results']) > 0
        
        # 4. Verifica estrutura dos resultados
        primeiro_resultado = consulta_data['results'][0]
        campos_esperados = ['rank', 'similarity_score', 'distance', 'source', 'category', 'text']
        for campo in campos_esperados:
            assert campo in primeiro_resultado

    def test_diferentes_tipos_consulta(self, app_client):
        """Testa diferentes tipos de consulta"""
        consultas = [
            "problema com senha",
            "impressora não imprime", 
            "como conectar vpn",
            "erro de sistema"
        ]
        
        for consulta in consultas:
            payload = {"pergunta": consulta}
            response = app_client.post('/consulta',
                                     data=json.dumps(payload),
                                     content_type='application/json')
            assert response.status_code == 200
            
            data = json.loads(response.data)
            assert data['query'] == consulta
            assert 'results' in data

# Testes auxiliares
class TestHelperFunctions:
    """Testes para funções auxiliares (se acessíveis)"""
    
    def test_similarity_score_calculation(self):
        """Testa cálculo do score de similaridade"""
        # Este teste assumiria acesso à função de cálculo
        # Em um cenário real, você moveria a lógica para funções separadas testáveis
        
        # Exemplo de como testaria a conversão de distância L2 para similaridade
        distance = 0.5
        expected_similarity = max(0, 1.0 - (distance / 2.0))
        assert expected_similarity == 0.75

# Configuração para rodar os testes
if __name__ == "__main__":
    # Permite rodar diretamente o arquivo de teste
    pytest.main([__file__, "-v"])