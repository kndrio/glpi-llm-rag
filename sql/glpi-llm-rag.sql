-- =====================================================
-- GLPI RAG - Consultas SQL para Extração de Dados
-- =====================================================
-- 
-- IMPORTANTE: Este script funciona com o schema original do GLPI.
-- Não é necessário alterar as tabelas do GLPI.
-- 
-- Objetivo: Extrair dados do GLPI para alimentar o sistema RAG
-- com adequada anonimização de informações pessoais (PII).
--
-- Tabelas utilizadas (schema original GLPI):
-- - glpi_tickets
-- - glpi_itilfollowups  
-- - glpi_itilcategories
-- - glpi_knowbaseitems
-- - glpi_knowbaseitemcategories
-- - glpi_knowbaseitems_knowbaseitemcategories
-- =====================================================

-- Verificação das tabelas principais
SELECT 'glpi_itilcategories' as tabela, COUNT(*) as total FROM glpi_itilcategories;
SELECT 'glpi_tickets' as tabela, COUNT(*) as total FROM glpi_tickets;
SELECT 'glpi_itilfollowups' as tabela, COUNT(*) as total FROM glpi_itilfollowups;
SELECT 'glpi_knowbaseitems' as tabela, COUNT(*) as total FROM glpi_knowbaseitems;

-- =====================================================
-- CONSULTA PRINCIPAL: Tickets Resolvidos com Follow-ups
-- =====================================================
-- 
-- Esta consulta extrai tickets fechados com suas resoluções
-- para alimentar o sistema RAG com casos resolvidos
--
-- ATENÇÃO: Esta consulta NÃO aplica anonimização diretamente.
-- A anonimização deve ser feita no código Python antes de 
-- armazenar os dados para o RAG.
--
SELECT
  t.id,
  t.name AS ticket_title,
  t.content AS ticket_description,
  f.content AS followup_content,
  c.completename AS category,
  t.date_creation,
  t.date_mod
FROM glpi_tickets t
LEFT JOIN glpi_itilfollowups f ON f.items_id = t.id
LEFT JOIN glpi_itilcategories c ON c.id = t.itilcategories_id
WHERE 
  t.status = 6 -- Status: Fechado
  AND t.is_deleted = 0 -- Não deletado
  AND t.content IS NOT NULL -- Tem descrição
  AND f.content IS NOT NULL -- Tem follow-up/resolução
  -- Filtros adicionais recomendados para produção:
  -- AND t.date_creation >= DATE_SUB(NOW(), INTERVAL 2 YEAR) -- Últimos 2 anos
  -- AND c.completename NOT LIKE '%Confidencial%' -- Exclui categorias sensíveis
ORDER BY t.date_mod DESC;

-- =====================================================
-- CONSULTA: Base de Conhecimento
-- =====================================================
--
-- Esta consulta extrai artigos da base de conhecimento
-- para enriquecer o contexto do sistema RAG
--
SELECT
  k.id,
  k.name AS kb_title,
  k.answer AS kb_content,
  c.name AS kb_category,
  k.date_creation,
  k.date_mod
FROM glpi_knowbaseitems k
LEFT JOIN glpi_knowbaseitems_knowbaseitemcategories kc ON kc.knowbaseitems_id = k.id
LEFT JOIN glpi_knowbaseitemcategories c ON c.id = kc.knowbaseitemcategories_id
WHERE 
  k.answer IS NOT NULL -- Tem conteúdo
  AND k.is_deleted = 0 -- Não deletado
  -- Filtros adicionais recomendados:
  -- AND k.is_faq = 1 -- Apenas FAQs públicas
ORDER BY k.date_mod DESC;

-- =====================================================
-- CONSULTAS AUXILIARES PARA ANÁLISE
-- =====================================================

-- Distribuição por categoria de tickets (para entender o dataset)
SELECT 
  c.completename AS category,
  COUNT(*) as total_tickets,
  COUNT(CASE WHEN t.status = 6 THEN 1 END) as resolved_tickets
FROM glpi_tickets t
LEFT JOIN glpi_itilcategories c ON c.id = t.itilcategories_id
WHERE t.is_deleted = 0
GROUP BY c.completename
ORDER BY total_tickets DESC
LIMIT 20;

-- Distribuição por categoria da base de conhecimento
SELECT 
  c.name AS category,
  COUNT(*) as total_articles
FROM glpi_knowbaseitems k
LEFT JOIN glpi_knowbaseitems_knowbaseitemcategories kc ON kc.knowbaseitems_id = k.id
LEFT JOIN glpi_knowbaseitemcategories c ON c.id = kc.knowbaseitemcategories_id
WHERE k.answer IS NOT NULL AND k.is_deleted = 0
GROUP BY c.name
ORDER BY total_articles DESC;

-- Análise temporal dos dados
SELECT 
  YEAR(t.date_creation) as ano,
  MONTH(t.date_creation) as mes,
  COUNT(*) as total_tickets,
  COUNT(CASE WHEN t.status = 6 THEN 1 END) as resolved_tickets
FROM glpi_tickets t
WHERE t.is_deleted = 0
  AND t.date_creation >= DATE_SUB(NOW(), INTERVAL 3 YEAR)
GROUP BY YEAR(t.date_creation), MONTH(t.date_creation)
ORDER BY ano DESC, mes DESC;

-- =====================================================
-- EXEMPLO DE CONSULTA COM FILTROS PARA PRODUÇÃO
-- =====================================================
--
-- Esta consulta inclui filtros mais restritivos para um
-- ambiente de produção real, mas SEM anonimização no SQL
-- (anonimização deve ser feita no código Python)
--
SELECT
  t.id,
  t.name AS ticket_title,
  t.content AS ticket_description,
  f.content AS followup_content,
  c.completename AS category,
  t.priority,
  t.urgency,
  t.impact,
  t.date_creation,
  t.date_mod,
  t.solvedate
FROM glpi_tickets t
LEFT JOIN glpi_itilfollowups f ON f.items_id = t.id 
  AND f.is_private = 0 -- Apenas follow-ups públicos
LEFT JOIN glpi_itilcategories c ON c.id = t.itilcategories_id
WHERE 
  t.status = 6 -- Fechado
  AND t.is_deleted = 0
  AND t.content IS NOT NULL
  AND f.content IS NOT NULL
  AND t.date_creation >= DATE_SUB(NOW(), INTERVAL 2 YEAR) -- Últimos 2 anos
  AND LENGTH(t.content) >= 20 -- Descrição mínima
  AND LENGTH(f.content) >= 20 -- Follow-up mínimo
  -- Filtros opcionais por categoria:
  -- AND c.completename LIKE '%DINFO%' -- Apenas categorias específicas
  -- AND c.completename NOT LIKE '%Confidencial%'
ORDER BY t.date_mod DESC
LIMIT 5000; -- Limita para processamento eficiente

-- =====================================================
-- PROCESSO DE ANONIMIZAÇÃO (IMPLEMENTAR NO PYTHON)
-- =====================================================
--
-- A anonimização deve ser implementada no código Python:
--
-- 1. Remover/mascarar emails:
--    re.sub(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', '[EMAIL_REMOVIDO]', text)
--
-- 2. Remover/mascarar telefones:
--    re.sub(r'\b(?:\+55\s?)?(?:\(\d{2}\)\s?)?\d{4,5}[-\s]?\d{4}\b', '[TELEFONE_REMOVIDO]', text)
--
-- 3. Remover CPF/CNPJ:
--    re.sub(r'\b\d{3}\.\d{3}\.\d{3}-\d{2}\b', '[CPF_REMOVIDO]', text)
--    re.sub(r'\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b', '[CNPJ_REMOVIDO]', text)
--
-- 4. Remover IPs:
--    re.sub(r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b', '[IP_REMOVIDO]', text)
--
-- 5. Remover nomes próprios (usar bibliotecas como spaCy ou presidio):
--    - Detectar entidades nomeadas (PERSON)
--    - Substituir por tokens genéricos
--
-- 6. Remover senhas/credentials:
--    re.sub(r'(?i)(senha|password|pwd|login)[\s:=]+\S+', r'\1: [REMOVIDO]', text)
--
-- =====================================================
-- INSTRUÇÕES PARA USO EM PRODUÇÃO:
-- =====================================================
--
-- 1. EXTRAÇÃO:
--    - Execute as consultas SQL para extrair dados brutos
--    - Use conexão segura com o banco GLPI
--    - Processe em lotes para não sobrecarregar o sistema
--
-- 2. ANONIMIZAÇÃO (no código Python):
--    - Aplique todas as regras de anonimização
--    - Use bibliotecas especializadas (presidio-analyzer, spaCy)
--    - Teste as regras com dados reais antes da produção
--    - Mantenha logs do processo de anonimização
--
-- 3. ARMAZENAMENTO:
--    - Salve apenas dados anonimizados no sistema RAG
--    - Não mantenha cópias dos dados originais
--    - Use criptografia para dados em repouso
--
-- 4. CONFORMIDADE:
--    - Documente o processo de anonimização
--    - Obtenha aprovações legais necessárias
--    - Implemente auditoria do processo
--    - Considere revisão periódica dos dados
--
-- 5. PERFORMANCE:
--    - Crie índices adequados nas tabelas GLPI
--    - Use LIMIT e paginação para grandes volumes
--    - Considere execução em horários de baixo uso
--    - Monitore impacto no sistema GLPI
--
-- =====================================================