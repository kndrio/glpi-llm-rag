# GLPI RAG - Sistema de Busca Semântica para Base de Conhecimento

Sistema de Recuperação Aumentada por Geração (RAG) para consultas semânticas em dados do GLPI, utilizando embeddings e busca vetorial.

## 🎯 Sobre o Projeto

Este projeto implementa um sistema RAG que permite consultas em linguagem natural sobre tickets resolvidos e base de conhecimento do GLPI. O sistema:

- Extrai dados do GLPI (tickets e KB)
- Aplica anonimização/PII scrubbing para proteção de dados
- Gera embeddings usando modelos de linguagem
- Indexa vetores usando FAISS para busca eficiente
- Fornece API REST para consultas semânticas

## 📁 Estrutura do Projeto

```
glpi-rag/
├── data/sample/           # Dados sintéticos (tickets e KB fictícios)
│   ├── tickets_sample.csv
│   └── knowbase_sample.csv
├── notebooks/             # Jupyter notebooks para processamento
│   ├── Extract-Prep.ipynb
│   └── Embed-Faiss.ipynb
├── src/
│   └── service-rag.py    # API Flask para consultas
├── sql/
│   └── glpi-llm-rag.sql  # Consultas SQL para extração GLPI
├── tests/
│   └── test_service.py   # Testes automatizados
├── requirements.txt      # Dependências do projeto
├── README.md            # Este arquivo
├── LICENSE              # Licença do projeto
└── .gitignore          # Arquivos ignorados pelo Git
```

## 🚀 Instalação e Configuração

### Pré-requisitos

- Python 3.9+
- Jupyter Notebook
- MySQL (para conexão com GLPI real)

### 1. Clone o repositório

```bash
git clone https://github.com/seu-usuario/glpi-rag.git
cd glpi-rag
```

### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

### 3. (Opcional) Para conexão com MySQL do GLPI

```bash
pip install mysqlclient
```

## 📊 Uso do Sistema

### Processamento dos Dados

#### 1. Extração e Preparação (Extract-Prep.ipynb)

```bash
jupyter notebook notebooks/Extract-Prep.ipynb
```

Este notebook:
- Carrega dados sintéticos de exemplo (ou conecta ao GLPI real)
- Aplica anonimização/PII scrubbing
- Processa e formata documentos
- Configura hyperparâmetros (chunk size, overlap, etc.)

#### 2. Geração de Embeddings (Embed-Faiss.ipynb)

```bash
jupyter notebook notebooks/Embed-Faiss.ipynb
```

Este notebook:
- Gera embeddings usando sentence-transformers
- Cria índice FAISS para busca vetorial
- Salva dados processados e configurações

### API do Sistema RAG

#### Iniciar o serviço

```bash
cd src
python src/service-rag.py
```

O serviço estará disponível em: `http://localhost:5005`

#### Endpoints disponíveis

- **GET /** - Health check e informações da API
- **GET /stats** - Estatísticas do sistema
- **POST /consulta** - Consulta semântica

#### Exemplo de consulta

```bash
curl -X POST http://localhost:5005/consulta \
  -H "Content-Type: application/json" \
  -d '{
    "pergunta": "problema com login no sistema",
    "top_k": 3,
    "min_score": 0.1
  }'
```

Resposta:
```json
{
  "query": "problema com login no sistema",
  "total_results": 3,
  "parameters": {
    "top_k": 3,
    "min_score": 0.1
  },
  "results": [
    {
      "rank": 1,
      "similarity_score": 0.8734,
      "distance": 0.2532,
      "source": "chamado",
      "category": "DINFO - SISTEMAS",
      "text": "Problema com login no sistema...",
      "document_id": 1,
      "embedding_index": 0
    }
  ]
}
```

### Hyperparâmetros Configuráveis

O sistema permite configurar diversos parâmetros:

- **Modelo de embedding**: `all-MiniLM-L6-v2` (padrão)
- **Chunk size**: Tamanho dos segmentos de texto
- **Overlap**: Sobreposição entre chunks
- **Top-K**: Número de resultados retornados
- **Min score**: Score mínimo de similaridade
- **Tipo de índice FAISS**: flat, ivf, hnsw

## 🔧 Testes

Execute os testes automatizados:

```bash
pytest tests/test_service.py -v
```

Com cobertura:

```bash
pytest tests/test_service.py --cov=src --cov-report=html -v
```

## 🗄️ Conexão com GLPI Real

Para usar dados reais do GLPI:

1. **Configure conexão com MySQL**:
   ```python
   # No notebook Extract-Prep.ipynb
   conn = MySQLdb.connect(
       host='seu-servidor-glpi',
       user='usuario',
       passwd='senha',
       db='glpi_database',
       charset='utf8mb4'
   )
   ```

2. **Execute consultas SQL**:
   - Use as consultas em `sql/epia-llm-rag.sql`
   - Ajuste filtros conforme sua necessidade

3. **Aplique anonimização**:
   - O notebook já inclui funções de PII scrubbing
   - Adapte conforme seus dados e políticas

## 🛡️ Segurança e Privacidade

### Anonimização de Dados

O sistema inclui funções de anonimização que removem:

- Emails
- Telefones
- CPF/CNPJ
- IPs
- Nomes próprios
- Senhas/credenciais

### Conformidade LGPD/GDPR

- Todos os dados são anonimizados antes do processamento
- Não há armazenamento permanente de dados pessoais
- Sistema projetado para "privacy by design"

## 📈 Performance e Escalabilidade

### Otimizações

- Índice FAISS para busca vetorial eficiente
- Processamento em lotes (batches)
- Configurações de cache para modelos
- Hyperparâmetros ajustáveis

### Monitoramento

- Logs de performance
- Métricas de similarity scores
- Estatísticas de uso via endpoint `/stats`

## 🚀 Deploy em Produção

### Usando Gunicorn

```bash
gunicorn --bind 0.0.0.0:5005 --workers 4 src.service-rag:app
```

### Docker (exemplo de Dockerfile)

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 5005

CMD ["gunicorn", "--bind", "0.0.0.0:5005", "src.service-rag:app"]
```

## 🔍 Exemplos de Uso

### Consultas típicas

- "Como resetar senha de usuário?"
- "Impressora não está funcionando"
- "Erro de conexão VPN"
- "Problema com email Outlook"
- "Como instalar software no Windows?"

### Casos de uso

1. **Suporte automatizado**: Respostas automáticas baseadas em casos similares
2. **Base de conhecimento inteligente**: Busca semântica em FAQs
3. **Análise de padrões**: Identificação de problemas recorrentes
4. **Treinamento de equipe**: Consulta a soluções históricas

## 🤝 Contribuindo

1. Fork o projeto
2. Crie uma branch para sua feature (`git checkout -b feature/AmazingFeature`)
3. Commit suas mudanças (`git commit -m 'Add some AmazingFeature'`)
4. Push para a branch (`git push origin feature/AmazingFeature`)
5. Abra um Pull Request

## 📄 Licença

Distribuído sob a licença MIT. Veja `LICENSE` para mais informações.

## ✨ Reconhecimentos

- **GLPI**: Sistema de gerenciamento de serviços de TI
- **Sentence Transformers**: Modelos de embedding
- **FAISS**: Biblioteca de busca vetorial eficiente
- **Flask**: Framework web minimalista

## 📞 Suporte

Para questões e suporte:

- 📧 Email: [seu-email@exemplo.com]
- 🐛 Issues: [GitHub Issues](https://github.com/seu-usuario/glpi-rag/issues)
- 📖 Documentação: [Wiki do projeto](https://github.com/seu-usuario/glpi-rag/wiki)

---

⚠️ **Importante**: Este projeto utiliza dados sintéticos para demonstração. Em produção, certifique-se de que todos os dados sejam adequadamente anonimizados e que as políticas de privacidade sejam respeitadas.

🎓 **Projeto Acadêmico**: Desenvolvido como parte de pesquisa em Inteligência Artificial aplicada a sistemas de gestão de serviços de TI.