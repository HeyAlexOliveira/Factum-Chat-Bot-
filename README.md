# Factum - Checador de Fatos 

Sistema de verificação de fatos baseado em Inteligência Artificial, desenvolvido para auxiliar na checagem de afirmações, especialmente no contexto eleitoral brasileiro (foco em 2026).

## Objetivo

Receber afirmações do usuário, consultar fontes confiáveis e classificar o conteúdo como **Verdadeiro**, **Falso**, ou **Indeterminado**, combinando API externa, busca local e Machine Learning.

## Funcionalidades Principais

- Consulta à **API oficial do Google Fact Check Tools**
- Filtragem de similaridade para evitar respostas ruins da API
- Busca em dataset local
- Modelo de Machine Learning como fallback
- Interface web responsiva e intuitiva
- Armazenamento das verificações no banco de dados

## Estrutura do Projeto

- `backend/app.py` → API principal (Flask)
- `backend/fact_check_service.py` → Consulta à API Google + filtragem
- `backend/ml_service.py` → Predição com Machine Learning
- `backend/train_model.py` → Treinamento do modelo
- `backend/data/dataset.json` → Dataset principal
- `backend/factum.db` → Banco SQLite
- `backend/ml/factum_model.joblib` → Modelo treinado
- `front/index.html` → Interface do usuário

## Coleta e Alimentação do Dataset

Utilizamos a biblioteca **factcheckexplorer** para coletar verificações da internet.

Observação importante: essa biblioteca retorna poucos resultados por busca. Por isso, a equipe criou um arquivo complementar chamado `alimentar_dataset.json`.

## Como atualizar o dataset

1. Execute o script de coleta (opcional):
   python collect_dataset.py

2. Copie todos os dados do arquivo `alimentar_dataset.json` e adicione no arquivo principal:
   backend/data/dataset.json

3. Treine novamente o modelo:
   cd backend
   python train_model.py

## Como Executar o Projeto

### 1. Criar ambiente virtual
python -m venv .venv

### 2. Ativar e instalar dependências
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt

### 3. Configurar chave da API

Configure a chave da Google Fact Check API. Sem ela, o sistema funciona normalmente usando apenas o modelo local.

Passos:
- Acesse: Google Cloud Console
- Crie ou selecione um projeto
- Ative a API Fact Check Tools API
- Vá em Credenciais → Criar credenciais → Chave de API
- Copie a chave (ex: começa com AIza...)

Crie ou edite o arquivo:
backend/.env

Adicione:
FACT_CHECK_API_KEY=SUA_CHAVE_AQUI

### 4. Treinar o modelo
cd backend
python train_model.py

### 5. Iniciar o backend
python app.py

API disponível em:
http://localhost:5000

### 6. Abrir o frontend
Abra o arquivo:
front/index.html
no navegador

## Comandos Úteis

python train_model.pypython app.py


## Fluxo de Verificação

1. Usuário envia uma afirmação
2. Sistema consulta a Google Fact Check API
3. Aplica filtro de similaridade
4. Se não encontrar resultado confiável → usa dataset local
5. Se necessário → usa Machine Learning
6. Retorna classificação, confiança e fonte

## Filtragem Implementada

O sistema só aceita resultados da API quando há alta similaridade com a afirmação. Caso contrário, ignora a API e usa dataset + ML para evitar respostas incorretas.

## Tecnologias Utilizadas

Backend: Python + Flask  
Frontend: HTML + CSS + JavaScript  
Machine Learning: scikit-learn (Logistic Regression + TF-IDF)  
Banco de Dados: SQLite  
API Externa: Google Fact Check Tools