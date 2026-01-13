# 🧬 CuMiDaVis - Cancer Microarray Data Visualization Dashboard

**CuMiDaVis** é um dashboard interativo e intuitivo para exploração e visualização de dados genômicos de câncer, especialmente projetado para trabalhar com o dataset **CuMiDa** (Curated Microarray Database). O projeto oferece múltiplas técnicas de visualização e análise exploratória de dados de alta dimensionalidade.

---

## 📋 Conteúdo

- [Visão Geral](#visão-geral)
- [Funcionalidades](#funcionalidades)
- [Requisitos e Instalação](#requisitos-e-instalação)
- [Como Usar](#como-usar)
- [Arquitetura do Projeto](#arquitetura-do-projeto)
- [Visualizações Disponíveis](#visualizações-disponíveis)
- [Configurações e Parâmetros](#configurações-e-parâmetros)
- [Estrutura de Dados](#estrutura-de-dados)
- [Licença](#licença)

---

## 🎯 Visão Geral

O **CuMiDaVis** é uma aplicação web construída com **Streamlit** que permite aos pesquisadores visualizar e explorar dados de microarray de diferentes tipos de câncer. A ferramenta se conecta ao repositório de dados públicos do CuMiDa (hospedado em `https://sbcb.inf.ufrgs.br/data/cumida/`) e oferece análises interativas e personalizáveis.

### Por que CuMiDaVis?

- **Exploração Intuitiva**: Interface amigável para seleção de tipos de câncer e datasets
- **Múltiplas Técnicas de Visualização**: PCA, t-SNE, UMAP, heatmaps, radar charts e muito mais
- **Análise Automática**: Identificação de genes mais impactantes usando Random Forest
- **Configurações Flexíveis**: Personalização completa de parâmetros de visualização
- **Dados em Tempo Real**: Carregamento direto do repositório CuMiDa

---

## ✨ Funcionalidades

### Configuração do Dashboard
- ✅ Seleção dinâmica de tipos de câncer
- ✅ Carregamento de múltiplos datasets por tipo de câncer
- ✅ Seleção automática dos 10 genes mais impactantes
- ✅ Seleção manual ou uso de todos os genes
- ✅ Normalização automática dos dados (StandardScaler)

### Visualizações de Redução Dimensional
- 📊 **PCA** - Redução para 2 componentes principais
- 📊 **t-SNE** - Visualização com preservação de relacionamentos locais
- 📊 **UMAP** - Mantém estrutura global e clusters locais
- 📊 **Scatterplot Matrix** - Análise de pares de genes

### Visualizações Estatísticas
- 📈 **Heatmap de Correlação** - Matriz de correlação entre genes
- 📈 **Violin Plot** - Distribuição de expressão gênica por tipo
- 📈 **Bar Chart** - Expressão média de genes por tipo
- 📈 **Line Chart** - Mudanças na expressão entre amostras
- 📈 **Histograma** - Distribuição de valores de expressão

### Visualizações Avançadas
- 🎯 **Parallel Coordinates** - Comparação de múltiplos genes
- 🎯 **Radar Chart** - Comparação radial entre tipos de câncer
- 🎯 **Scatter Plot com Regressão** - Tendências entre dois genes
- 🎯 **Distribuição de Classes** - Frequência de tipos no dataset
- 🎯 **Correlation Scatter** - Relações entre pares de genes

---

## 📦 Requisitos e Instalação

### Pré-requisitos
- **Python 3.8+**
- **pip** ou **conda**
- Conexão à internet (para buscar dados do CuMiDa)

### Instalação

1. **Clone o repositório**
```bash
git clone https://github.com/seu-usuario/CuMiDaVis.git
cd CuMiDaVis
```

2. **Crie um ambiente virtual (recomendado)**
```bash
python -m venv venv
source venv/bin/activate  # No Windows: venv\Scripts\activate
```

3. **Instale as dependências**
```bash
pip install -r requirements.txt
```

### Dependências Principais
| Pacote | Versão | Propósito |
|--------|--------|----------|
| Streamlit | Latest | Framework web interativo |
| Plotly | Latest | Visualizações interativas |
| scikit-learn | Latest | ML e pré-processamento |
| pandas | Latest | Manipulação de dados |
| numpy | >=1.21,<1.25 | Computação numérica |
| umap-learn | Latest | Redução dimensional UMAP |
| BeautifulSoup4 | Latest | Web scraping |

---

## 🚀 Como Usar

### Executar a Aplicação

```bash
streamlit run main.py
```

A aplicação será aberta em `http://localhost:8501`

### Fluxo de Uso

1. **Selecione o Tipo de Câncer**
   - Dropdown na seção "1. Select Cancer Type" do sidebar
   - A ferramenta carrega dinamicamente todos os tipos disponíveis

2. **Escolha o Dataset**
   - Selecione entre os datasets disponíveis para o tipo de câncer escolhido
   - Os dados são carregados sob demanda do servidor CuMiDa

3. **Configure os Genes**
   - Opção 1: Use os 10 genes mais impactantes (automático)
   - Opção 2: Use todos os genes do dataset
   - Opção 3: Selecione genes específicos manualmente

4. **Ajuste as Configurações de Visualização**
   - Parâmetros de PCA, t-SNE, UMAP
   - Limite de genes para heatmap
   - Gene para Violin Plot
   - Número de genes para Scatterplot Matrix

5. **Explore as Visualizações**
   - Todas as visualizações são interativas
   - Hover para ver detalhes
   - Zoom, pan e download de gráficos

---

## 🏗️ Arquitetura do Projeto

### Estrutura de Arquivos
```
CuMiDaVis/
├── main.py                    # Aplicação Streamlit principal
├── config.py                  # Funções de configuração e carregamento de dados
├── visualizations.py          # Funções de visualização
├── requirements.txt           # Dependências do projeto
├── LICENSE                    # Licença MIT
└── README.md                  # Este arquivo
```

### Fluxo de Dados

```
┌─────────────────────────────────────────────────────────────┐
│  CuMiDa Dataset Repository (SBCB UFRGS)                    │
│  https://sbcb.inf.ufrgs.br/data/cumida/Genes/              │
└──────────────────────┬──────────────────────────────────────┘
                       │ fetch_cancer_types()
                       │ fetch_datasets_for_cancer_type()
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  config.py - Data Loading & Configuration                  │
│  • load_data(url)                                           │
│  • setup_sidebar()                                          │
│  • get_top_genes()                                          │
│  • StandardScaler normalization                             │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  main.py - Application Core                                │
│  • Orchestra visualizações                                  │
│  • Gerencia estado da aplicação                             │
│  • Tratamento de erros                                      │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  visualizations.py - Visualization Functions               │
│  • Redução dimensional (PCA, t-SNE, UMAP)                   │
│  • Visualizações estatísticas                               │
│  • Visualizações avançadas (Radar, Parallel, etc)           │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  Dashboard Interativo (Streamlit Web App)                  │
│  http://localhost:8501                                      │
└─────────────────────────────────────────────────────────────┘
```

---

## 📊 Visualizações Disponíveis

### 1. Redução Dimensional

#### PCA - Análise de Componentes Principais
- **Descrição**: Reduz dados de alta dimensionalidade a 2 componentes principais
- **Uso**: Identificar clusters e padrões gerais nos dados
- **Parâmetros**: Número de componentes (2-3)

#### t-SNE - t-Distributed Stochastic Neighbor Embedding
- **Descrição**: Preserva relacionamentos locais entre pontos de dados
- **Uso**: Visualizar clusters finos e estruturas locais
- **Parâmetros**: Perplexity (5-50), geralmente 30 é um bom padrão

#### UMAP - Uniform Manifold Approximation and Projection
- **Descrição**: Mantém tanto estrutura global quanto local
- **Uso**: Exploração geral de dados com bom balanceamento
- **Parâmetros**: 
  - Neighbors (5-50): Quanto mais alto, mais ênfase em estrutura global
  - Min Distance (0.0-1.0): Quanto menor, mais aperto dos clusters

### 2. Heatmap de Correlação
- **Descrição**: Mostra correlações entre genes selecionados
- **Uso**: Identificar genes coexpressos
- **Escala**: -1 a 1 (Viridis color scale)
- **Limite configurável**: Até 50 genes

### 3. Scatterplot Matrix
- **Descrição**: Matriz de gráficos de dispersão para pares de genes
- **Uso**: Análise bivariada de múltiplos genes
- **Genes**: Configurável de 2-5

### 4. Parallel Coordinates
- **Descrição**: Linha para cada amostra, eixos para genes
- **Uso**: Comparar perfis de expressão across múltiplos genes
- **Genes**: Até 10 genes mais importantes

### 5. Violin Plot
- **Descrição**: Distribuição de expressão de um gene por tipo de câncer
- **Uso**: Entender variabilidade dentro de cada tipo
- **Configurável**: Seleção de gene individual

### 6. Bar Chart
- **Descrição**: Expressão média de um gene por tipo de câncer
- **Uso**: Comparação direta entre tipos
- **Configurável**: Seleção de gene individual

### 7. Radar Chart
- **Descrição**: Comparação radial de até 10 genes entre tipos
- **Uso**: Visualizar perfis característicos de cada tipo
- **Vantagem**: Formato intuitivo para comparação multidimensional

### 8. Line Chart
- **Descrição**: Expressão de um gene through amostras
- **Uso**: Observar padrões de mudança através da sequência de amostras

### 9. Scatter Plot com Regressão
- **Descrição**: Relação entre dois genes com linha de tendência
- **Uso**: Detectar correlações e relações lineares
- **Linha**: OLS (Ordinary Least Squares)

### 10. Histograma de Distribuição
- **Descrição**: Frequência de valores de expressão
- **Uso**: Entender distribuição geral dos dados
- **Box Plot**: Incluso para quartis

### 11. Distribuição de Classes
- **Descrição**: Contagem de amostras por tipo de câncer
- **Uso**: Verificar balanceamento do dataset

### 12. Correlation Scatter Plot
- **Descrição**: Scatter plot entre dois genes com colores por tipo
- **Uso**: Visualizar relações bivariadas com categoria

---

## ⚙️ Configurações e Parâmetros

### Configurações do Sidebar

#### Seção 1: Seleção de Tipo de Câncer
- **Opções**: Todas as categorias disponíveis no CuMiDa
- **Padrão**: Primeira opção carregada dinamicamente

#### Seção 2: Seleção de Dataset
- **Opções**: Datasets específicos do tipo escolhido
- **Carregamento**: Sob demanda (cached com @st.cache_data)

#### Seção 3: Configuração de Genes
```python
use_top_genes: bool         # Usar 10 genes mais importantes
use_all_genes: bool         # Usar todos os genes
select_genes: list[str]     # Seleção manual (padrão: primeiros 5)
```

#### Seção 4: Redução Dimensional
```python
pca_components: int         # Range: 2-3
perplexity: int            # t-SNE: 5-50 (default: 30)
n_neighbors: int           # UMAP: 5-50 (default: 15)
min_dist: float            # UMAP: 0.0-1.0 (default: 0.1)
```

#### Seção 5: Gráficos Avançados
```python
heatmap_limit: int              # 10 até n_genes (default: 50)
selected_gene_for_violin: str   # Gene selecionado
scatterplot_limit: int          # 2-5 genes (default: 3)
```

---

## 📈 Estrutura de Dados

### Formato esperado do CSV
O dataset deve conter:
```
samples | type  | GENE1 | GENE2 | GENE3 | ... | GENEN
--------|-------|-------|-------|-------|-----|--------
SA-1    | TypeA | 3.41  | 2.15  | 1.23  | ... | 4.56
SA-2    | TypeA | 3.52  | 2.24  | 1.32  | ... | 4.67
SB-1    | TypeB | 1.23  | 4.56  | 3.21  | ... | 2.34
...     | ...   | ...   | ...   | ...   | ... | ...
```

### Colunas Obrigatórias
| Coluna | Tipo | Descrição |
|--------|------|-----------|
| samples | str | Identificador único da amostra |
| type | str | Tipo/classe do câncer ou control |
| [GENE1...GENEN] | float | Valores de expressão gênica log-transformados |

### Pré-processamento Automático
1. **Normalização**: StandardScaler aplicado a todas as features de genes
2. **Filtro**: Colunas 0-1 (samples, type) excluídas do processamento
3. **Validação**: Verificação de NaN e valores inválidos

---

## 🔬 Seleção Automática de Genes Impactantes

O método `get_top_genes()` usa **Random Forest Classifier** para identificar genes mais relevantes:

```python
def get_top_genes(data, target_column='type', n_genes=10):
    # 1. Extrai features (genes) das colunas 2+
    # 2. Split 70/30 train/test
    # 3. Treina Random Forest
    # 4. Extrai feature importance
    # 5. Retorna top 10 genes
```

**Vantagens**:
- Captura importância não-linear
- Lida com interações entre genes
- Rápido para seleção inicial

---

## 🛠️ Desenvolvimento

### Adicionar Nova Visualização

Para adicionar uma nova visualização, siga este padrão em `visualizations.py`:

```python
def plot_nova_visualizacao(data, normalized_data, **params):
    st.write("### Título da Visualização")
    st.write("Descrição educacional da visualização.")
    
    # Criar figura com plotly ou matplotlib
    fig = px.scatter(...)  # ou plt.figure()
    
    # Exibir
    st.plotly_chart(fig, use_container_width=True)
    # ou
    st.pyplot(fig)
```

Depois adicione a chamada em `main.py`:
```python
plot_nova_visualizacao(data, normalized_data, params)
```

### Adicionar Novo Tipo de Câncer

Os tipos de câncer são carregados dinamicamente do servidor CuMiDa, então novos tipos aparecerão automaticamente quando adicionados ao repositório.

---

## 🐛 Troubleshooting

### Erro: "No columns selected for visualization"
- **Causa**: Nenhuma coluna foi selecionada na configuração
- **Solução**: Verifique se "Use All Genes" está ativado ou selecione genes manualmente

### Erro: "Normalized data is empty"
- **Causa**: Não há dados válidos após normalização
- **Solução**: Verifique se o dataset foi carregado corretamente

### Erro: "Key error generating visualizations"
- **Causa**: Parâmetro configurado não existe no dataframe
- **Solução**: Recarregue a página ou selecione novamente as configurações

### Conexão lenta com CuMiDa
- **Causa**: Servidor remoto pode estar lento
- **Solução**: Dados são cached localmente após primeiro carregamento
- **Cache**: Limpe com `streamlit cache clear` se necessário

### t-SNE toma muito tempo
- **Causa**: Muitos genes ou amostras e parâmetros padrão
- **Solução**: Reduza perplexity ou use menos genes

---

## 📚 Referências

- **CuMiDa Database**: https://sbcb.inf.ufrgs.br/cumida/
- **Streamlit Docs**: https://docs.streamlit.io/
- **Plotly Docs**: https://plotly.com/python/
- **scikit-learn**: https://scikit-learn.org/
- **UMAP**: https://umap-learn.readthedocs.io/

---

## 📝 Contribuições

Contribuições são bem-vindas! Por favor:

1. Faça um Fork do repositório
2. Crie uma branch para sua feature (`git checkout -b feature/AmazingFeature`)
3. Commit suas mudanças (`git commit -m 'Add some AmazingFeature'`)
4. Push para a branch (`git push origin feature/AmazingFeature`)
5. Abra um Pull Request

---

## 📄 Licença

Este projeto está licenciado sob a Licença MIT - veja o arquivo [LICENSE](LICENSE) para detalhes.

**Copyright © 2024 Fernando Kavinsky**

---

## 👤 Autor

**Fernando Kavinsky**
- GitHub: [@seu-usuario](https://github.com/seu-usuario)
- Email: seu-email@example.com

---

## 🙏 Agradecimentos

- **SBCB/UFRGS**: Pelo dataset CuMiDa e infraestrutura
- **Comunidade Python**: Pelos incríveis pacotes científicos
- **Streamlit**: Pela excelente framework de web apps
- Todos os contribuidores que ajudaram a melhorar este projeto

---

## ❓ FAQ

### P: Posso usar este projeto com meus próprios dados?
**R**: Não diretamente, pois está hardcoded para CuMiDa. Você pode modificar `config.py` para carregar dados locais.

### P: Quantos dados posso visualizar?
**R**: Depende da sua máquina. Recomendamos até 10K-20K amostras. t-SNE é particularmente sensível a número de amostras.

### P: Como atualizo para novos dados no CuMiDa?
**R**: Limpe o cache com `streamlit cache clear` ou reinicie a aplicação.

### P: Posso fazer deploy disso online?
**R**: Sim! Use Streamlit Cloud, Heroku, ou qualquer servidor suportando Python + Streamlit.

---

**Última atualização**: 13 de Janeiro de 2026