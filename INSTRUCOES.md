# Trabalho Final — Cadeia de Transformação: Insumos e Produtos Finais

## Guia Completo de Implementação

---

## Sumário

1. [Visão Geral do Projeto](#1-visão-geral-do-projeto)
2. [Ambiente e Configuração](#2-ambiente-e-configuração)
3. [Base de Dados](#3-base-de-dados)
4. [Etapa 1 — Processamento de Texto e NLP com spaCy](#4-etapa-1--processamento-de-texto-e-nlp-com-spacy)
5. [Etapa 2 — Extração de NER com Dependências Sintáticas](#5-etapa-2--extração-de-ner-com-dependências-sintáticas)
6. [Etapa 3 — Mapeamento Métrico das Entidades](#6-etapa-3--mapeamento-métrico-das-entidades)
7. [Etapa 4 — Enriquecimento de Dados com GPT](#7-etapa-4--enriquecimento-de-dados-com-gpt)
8. [Etapa 5 — Clusterização com K-Means (Dependências Sintáticas)](#8-etapa-5--clusterização-com-k-means-dependências-sintáticas)
9. [Etapa 6 — Visualização com t-SNE / DBSCAN](#9-etapa-6--visualização-com-t-sne--dbscan)
10. [Etapa 7 — Visualizações Complementares](#10-etapa-7--visualizações-complementares)
11. [Estrutura Sugerida do Notebook Final](#11-estrutura-sugerida-do-notebook-final)
12. [Referência ao Notebook de Aula](#12-referência-ao-notebook-de-aula)
13. [Checklist de Entrega](#13-checklist-de-entrega)

---

## 1. Visão Geral do Projeto

### Tema

**Cadeia de Transformação: Insumos e Produtos Finais.**

O projeto consiste em construir um pipeline completo de NLP (Processamento de Linguagem Natural) que:

1. Carrega e trata textos da base `dl-2024` (Kaggle).
2. Usa o **spaCy** para análise morfológica, sintática e reconhecimento de entidades nomeadas (NER).
3. Foca no mapeamento de duas categorias de entidades:
   - **`INSUMO`** (Insumos / Matéria-Prima) — ex.: *petróleo*, *minério de ferro*, *celulose*, *algodão*.
   - **`PRODUTO_FINAL`** (Produtos Finais) — ex.: *gasolina*, *aço*, *papel*, *tecido*.
4. Enriquece a base com frases geradas via **GPT** que demonstram a transformação insumo → produto.
5. Clusteriza as dependências sintáticas usando **K-Means**.
6. Visualiza os clusters com **t-SNE** e/ou **DBSCAN**.

### Foco do NER

O NER deve ser treinado ou ajustado para identificar especificamente:

| Label             | Descrição                               | Exemplos                                        |
| ----------------- | ----------------------------------------- | ----------------------------------------------- |
| `INSUMO`        | Matéria-prima ou insumo de produção    | petróleo, minério, algodão, celulose, látex |
| `PRODUTO_FINAL` | Produto resultante de uma transformação | gasolina, aço, papel, tecido, borracha         |

---

## 2. Ambiente e Configuração

### 2.1 Requisitos de Sistema

| Requisito            | Especificação                                                   |
| -------------------- | ----------------------------------------------------------------- |
| **Python**     | 3.12 (obrigatório)                                               |
| **CUDA**       | Versão estritamente compatível com Python 3.12 (ex.: CUDA 12.x) |
| **GPU**        | NVIDIA com suporte a CUDA (recomendado, mas CPU é aceita)        |
| **Plataforma** | Google Colab (recomendado) ou máquina local com GPU NVIDIA       |

### 2.2 Instalação de Dependências

Execute na primeira célula do notebook:

```python
# ── Dependências base ──
!pip install -q transformers torch torchvision torchaudio
!pip install -q spacy datasets scikit-learn matplotlib seaborn
!pip install -q openai                          # para integração com GPT
!pip install -q kagglehub                       # para baixar o dataset
!pip install -q umap-learn                      # opcional, para UMAP

# ── Modelo spaCy para Português (grande, com vetores) ──
!python -m spacy download pt_core_news_lg
```

### 2.3 Verificação do CUDA

```python
import torch

print(f"Python: {__import__('sys').version}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA disponível: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA versão: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando device: {device}")
```

> **⚠️ IMPORTANTE**: A versão do CUDA deve ser estritamente compatível com Python 3.12 e com a versão do PyTorch instalada. No Google Colab, isso geralmente é gerenciado automaticamente.

### 2.4 Configuração do Kaggle (para download do dataset)

No Google Colab:

```python
import os

# Opção 1: Upload manual do kaggle.json
from google.colab import files
files.upload()  # faça upload do kaggle.json

!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

# Opção 2: Usando kagglehub (mais simples)
import kagglehub
path = kagglehub.dataset_download("georgekurokijr/dl-2024")
print(f"Dataset baixado em: {path}")
```

---

## 3. Base de Dados

### 3.1 Dataset: `dl-2024` (Kaggle)

- **Identificador Kaggle**: `georgekurokijr/dl-2024`
- **Conteúdo**: CSV(s) com textos relacionados a processos de fabricação, tecnologias de produção e insumos industriais.
- **Codificação**: `latin-1` (ISO-8859-1) — tratar corretamente o charset é **obrigatório**.

### 3.2 Carregamento e Tratamento de Charset

```python
import pandas as pd
import os

def carregar_csv_latin1(caminho: str, sep=None) -> pd.DataFrame:
    """
    Carrega um CSV tratando a codificação latin-1.
    Tenta detectar automaticamente o separador se não fornecido.
    """
    if sep is None:
        # Tenta detectar o separador lendo as primeiras linhas
        with open(caminho, "r", encoding="latin-1") as f:
            primeira_linha = f.readline()
        if ";" in primeira_linha:
            sep = ";"
        elif "\t" in primeira_linha:
            sep = "\t"
        else:
            sep = ","
  
    df = pd.read_csv(caminho, encoding="latin-1", sep=sep)
    return df

# Carregar todos os CSVs do dataset
dataset_path = "caminho/para/dl-2024/"  # ajustar conforme download
csv_files = [f for f in os.listdir(dataset_path) if f.endswith(".csv")]

dataframes = {}
for f in csv_files:
    nome = os.path.splitext(f)[0]
    dataframes[nome] = carregar_csv_latin1(os.path.join(dataset_path, f))
    print(f"Carregado: {f} → {dataframes[nome].shape}")
```

### 3.3 Preparação do Corpus de Texto

Criar um dataset unificado de textos combinando campos relevantes (ex.: título + descrição):

```python
# Ajustar nomes de colunas conforme o CSV real do dataset
# Exemplo baseado no notebook de aula:
df_textos = pd.DataFrame()
df_textos["titulo"] = df["Título_Público"].fillna("")      # ajustar nome
df_textos["descricao"] = df["Descricao_pública"].fillna("")  # ajustar nome
df_textos["texto"] = df_textos["titulo"] + ". " + df_textos["descricao"]
df_textos["texto"] = df_textos["texto"].str.strip()

# Remover textos vazios ou muito curtos
df_textos = df_textos[df_textos["texto"].str.len() > 20].reset_index(drop=True)
print(f"Total de textos no corpus: {len(df_textos)}")
```

---

## 4. Etapa 1 — Processamento de Texto e NLP com spaCy

### 4.1 Carregamento do Modelo spaCy

```python
import spacy

# Carregar o modelo grande para português (inclui vetores de 300d)
nlp = spacy.load("pt_core_news_lg")

print(f"Pipeline: {nlp.pipe_names}")
print(f"Vocabulário: {len(nlp.vocab)} tokens")
```

### 4.2 Tratamento Correto de Charset no Pipeline NLP

> **Requisito obrigatório**: O charset deve ser tratado corretamente em todo o pipeline.

```python
def tratar_texto(texto: str) -> str:
    """
    Normaliza o texto para processamento NLP.
    Garante codificação UTF-8 correta.
    """
    if isinstance(texto, bytes):
        texto = texto.decode("latin-1")
  
    # Normalização Unicode
    import unicodedata
    texto = unicodedata.normalize("NFKD", texto)
  
    # Remover caracteres de controle (exceto quebras de linha)
    texto = "".join(
        c for c in texto 
        if not unicodedata.category(c).startswith("C") or c in "\n\r\t"
    )
  
    return texto.strip()

# Aplicar ao corpus
df_textos["texto_limpo"] = df_textos["texto"].apply(tratar_texto)
```

### 4.3 Adição de Novos Vocabulários para Part of Speech

> **Requisito obrigatório**: Adicionar vocabulário customizado para o domínio de insumos e produtos.

```python
from spacy.tokens import Doc

# ── Vocabulário específico do domínio ──
VOCABULARIO_INSUMOS = [
    "petróleo", "minério", "celulose", "algodão", "bauxita", "látex",
    "cana-de-açúcar", "soja", "milho", "trigo", "caulim", "grafite",
    "polietileno", "polipropileno", "silício", "urânio", "cobre",
    "ferro-gusa", "calcário", "argila", "areia", "brita"
]

VOCABULARIO_PRODUTOS = [
    "gasolina", "diesel", "querosene", "aço", "alumínio", "papel",
    "tecido", "borracha", "açúcar", "etanol", "farinha", "óleo",
    "plástico", "vidro", "cimento", "cerâmica", "fertilizante",
    "medicamento", "tinta", "solvente"
]

# Adicionar palavras ao vocabulário do spaCy para POS correto
for palavra in VOCABULARIO_INSUMOS + VOCABULARIO_PRODUTOS:
    nlp.vocab[palavra]  # Força inclusão no vocabulário
    # Definir que são substantivos (NOUN)
    nlp.vocab[palavra].is_alpha = True

print(f"Vocabulário expandido com {len(VOCABULARIO_INSUMOS)} insumos "
      f"e {len(VOCABULARIO_PRODUTOS)} produtos.")
```

### 4.4 Análise Morfológica e Sintática (Part of Speech)

```python
# Exemplo de análise POS
texto_exemplo = "O petróleo é refinado para produzir gasolina e diesel."
doc = nlp(texto_exemplo)

print("=" * 80)
print("ANÁLISE MORFOLÓGICA E SINTÁTICA (POS + Dependências)")
print("=" * 80)
print(f"{'Token':<20} {'POS':<8} {'POS (fino)':<15} {'DEP':<12} {'HEAD':<20} {'MORPH'}")
print("-" * 100)

for token in doc:
    print(f"{token.text:<20} {token.pos_:<8} {token.tag_:<15} "
          f"{token.dep_:<12} {token.head.text:<20} {token.morph}")
```

---

## 5. Etapa 2 — Extração de NER com Dependências Sintáticas

### 5.1 Treinamento do NER Customizado

> **Requisito obrigatório**: O NER deve focar nas categorias `INSUMO` e `PRODUTO_FINAL`.

#### 5.1.1 Dados de Treinamento

Crie exemplos anotados manualmente para as entidades do domínio:

```python
DADOS_TREINO_NER = [
    # (texto, {"entities": [(início, fim, label), ...]})
  
    # Insumos → Produtos
    ("O petróleo é refinado para produzir gasolina e diesel.",
     {"entities": [(2, 10, "INSUMO"), (36, 44, "PRODUTO_FINAL"), (47, 53, "PRODUTO_FINAL")]}),
  
    ("A celulose extraída da madeira é transformada em papel.",
     {"entities": [(2, 10, "INSUMO"), (50, 55, "PRODUTO_FINAL")]}),
  
    ("O minério de ferro passa por fundição para gerar aço.",
     {"entities": [(2, 18, "INSUMO"), (49, 52, "PRODUTO_FINAL")]}),
  
    ("O algodão é fiado e tecido para produzir tecidos têxteis.",
     {"entities": [(2, 9, "INSUMO"), (41, 56, "PRODUTO_FINAL")]}),
  
    ("A bauxita é processada para obter alumínio.",
     {"entities": [(2, 9, "INSUMO"), (34, 42, "PRODUTO_FINAL")]}),
  
    ("O látex natural é vulcanizado para produzir borracha.",
     {"entities": [(2, 14, "INSUMO"), (44, 52, "PRODUTO_FINAL")]}),
  
    ("A cana-de-açúcar é moída para produzir açúcar e etanol.",
     {"entities": [(2, 16, "INSUMO"), (39, 45, "PRODUTO_FINAL"), (48, 54, "PRODUTO_FINAL")]}),
  
    ("A soja é prensada para a produção de óleo de soja.",
     {"entities": [(2, 6, "INSUMO"), (37, 50, "PRODUTO_FINAL")]}),
  
    ("O silício é purificado para a fabricação de chips semicondutores.",
     {"entities": [(2, 9, "INSUMO"), (44, 64, "PRODUTO_FINAL")]}),
  
    ("O calcário é aquecido para produzir cimento Portland.",
     {"entities": [(2, 10, "INSUMO"), (36, 53, "PRODUTO_FINAL")]}),
  
    # Adicionar mais exemplos conforme necessário (mínimo ~20-30 para resultados razoáveis)
    # ⚠️ A quantidade e qualidade dos exemplos impacta diretamente a performance do NER
]

print(f"Total de exemplos de treino: {len(DADOS_TREINO_NER)}")
```

#### 5.1.2 Treinamento do Pipeline NER

```python
import random
import spacy
from spacy.training import Example
from spacy.util import minibatch, compounding

# Criar um pipeline limpo (evita conflitos com vetores estáticos do pt_core_news_lg)
nlp_ner = spacy.blank("pt")

# Adicionar o componente NER
ner = nlp_ner.add_pipe("ner", last=True)

# Registrar as labels
for _, anotacoes in DADOS_TREINO_NER:
    for ent in anotacoes.get("entities"):
        ner.add_label(ent[2])

# ── Treinamento ──
N_EPOCHS = 30
DROPOUT = 0.35

# Inicializar o otimizador
optimizer = nlp_ner.begin_training()

print("Iniciando treinamento do NER...")
for epoch in range(N_EPOCHS):
    random.shuffle(DADOS_TREINO_NER)
    losses = {}
  
    batches = minibatch(DADOS_TREINO_NER, size=compounding(4.0, 32.0, 1.001))
    for batch in batches:
        examples = []
        for text, annotations in batch:
            doc = nlp_ner.make_doc(text)
            example = Example.from_dict(doc, annotations)
            examples.append(example)
      
        nlp_ner.update(examples, drop=DROPOUT, sgd=optimizer, losses=losses)
  
    if (epoch + 1) % 5 == 0:
        print(f"  Época {epoch + 1}/{N_EPOCHS} — Loss NER: {losses.get('ner', 0):.4f}")

print("Treinamento concluído!")

# Salvar modelo treinado
nlp_ner.to_disk("modelo_ner_cadeia_transformacao")
print("Modelo salvo em: modelo_ner_cadeia_transformacao/")
```

### 5.2 Extração Combinada: NER + Dependências Sintáticas

> **Requisito obrigatório**: A extração de NER deve ser combinada com as dependências sintáticas do texto.

```python
# Carregar modelo NER treinado
nlp_ner_trained = spacy.load("modelo_ner_cadeia_transformacao")

# Usar o modelo completo (pt_core_news_lg) para dependências sintáticas
nlp_full = spacy.load("pt_core_news_lg")

def extrair_ner_com_dependencias(texto: str) -> list:
    """
    Extrai entidades NER e combina com as dependências sintáticas.
    Retorna uma lista de dicionários com entidade + contexto sintático.
    """
    # NER com modelo treinado
    doc_ner = nlp_ner_trained(texto)
  
    # Análise sintática com modelo completo
    doc_syntax = nlp_full(texto)
  
    resultados = []
  
    for ent in doc_ner.ents:
        # Encontrar os tokens correspondentes no doc sintático
        tokens_ent = [t for t in doc_syntax if t.idx >= ent.start_char and t.idx < ent.end_char]
      
        # Coletar informações de dependência
        deps_info = []
        for token in tokens_ent:
            deps_info.append({
                "token": token.text,
                "pos": token.pos_,
                "tag": token.tag_,
                "dep": token.dep_,
                "head": token.head.text,
                "head_pos": token.head.pos_,
                "children": [child.text for child in token.children],
            })
      
        resultados.append({
            "entidade": ent.text,
            "label": ent.label_,
            "inicio": ent.start_char,
            "fim": ent.end_char,
            "n_caracteres": len(ent.text),
            "dependencias": deps_info,
            "dep_principal": deps_info[0]["dep"] if deps_info else "UNKNOWN",
            "head_principal": deps_info[0]["head"] if deps_info else "UNKNOWN",
            "contexto_sintatico": " → ".join(
                [f"{d['token']}({d['dep']}→{d['head']})" for d in deps_info]
            ),
        })
  
    return resultados

# ── Aplicar a todo o corpus ──
todas_entidades = []

for idx, row in df_textos.iterrows():
    texto = row["texto_limpo"]
    entidades = extrair_ner_com_dependencias(texto)
  
    for ent in entidades:
        ent["texto_id"] = idx
        ent["texto_original"] = texto[:200]  # primeiros 200 chars para referência
        todas_entidades.append(ent)

df_entidades = pd.DataFrame(todas_entidades)
print(f"Total de entidades extraídas: {len(df_entidades)}")
print(f"\nDistribuição por label:")
print(df_entidades["label"].value_counts())
```

---

## 6. Etapa 3 — Mapeamento Métrico das Entidades

> **Requisito obrigatório**: Contagem de caracteres e posição exata (índices) de cada entidade na frase.

```python
def mapear_metricas_entidade(texto: str, entidades: list) -> pd.DataFrame:
    """
    Para cada entidade encontrada, gera o mapeamento métrico:
    - Contagem de caracteres
    - Posição exata (índice inicial e final)
    - Posição relativa na frase (percentual)
    """
    metricas = []
  
    for ent in entidades:
        metricas.append({
            "entidade": ent["entidade"],
            "label": ent["label"],
            "n_caracteres": ent["n_caracteres"],
            "indice_inicio": ent["inicio"],
            "indice_fim": ent["fim"],
            "posicao_relativa": round(ent["inicio"] / max(len(texto), 1), 4),
            "comprimento_frase": len(texto),
            "percentual_ocupacao": round(ent["n_caracteres"] / max(len(texto), 1) * 100, 2),
        })
  
    return pd.DataFrame(metricas)

# ── Aplicar o mapeamento métrico ──
todas_metricas = []

for idx, row in df_textos.iterrows():
    texto = row["texto_limpo"]
    entidades = extrair_ner_com_dependencias(texto)
  
    if entidades:
        df_metricas = mapear_metricas_entidade(texto, entidades)
        df_metricas["texto_id"] = idx
        todas_metricas.append(df_metricas)

if todas_metricas:
    df_metricas_total = pd.concat(todas_metricas, ignore_index=True)
    print(f"Mapeamento métrico gerado para {len(df_metricas_total)} entidades.")
    print("\nEstatísticas do mapeamento:")
    print(df_metricas_total.describe())
else:
    print("⚠️ Nenhuma entidade encontrada para mapeamento.")
```

### 6.1 Exemplo de Saída Esperada

| entidade  | label         | n_caracteres | indice_inicio | indice_fim | posicao_relativa | comprimento_frase | percentual_ocupacao |
| --------- | ------------- | ------------ | ------------- | ---------- | ---------------- | ----------------- | ------------------- |
| petróleo | INSUMO        | 8            | 2             | 10         | 0.0370           | 54                | 14.81               |
| gasolina  | PRODUTO_FINAL | 8            | 36            | 44         | 0.6667           | 54                | 14.81               |
| diesel    | PRODUTO_FINAL | 6            | 47            | 53         | 0.8704           | 54                | 11.11               |

---

## 7. Etapa 4 — Enriquecimento de Dados com GPT

> **Requisito obrigatório**: Uso obrigatório de suporte do GPT para automação do enriquecimento da base.

### 7.1 Objetivo

Gerar frases contextuais que demonstrem a cadeia de transformação: **insumo sendo transformado em produto**. Isso expande a base de treino do NER e melhora a qualidade do modelo.

### 7.2 Configuração da API OpenAI

```python
import openai

# Configurar a chave da API
openai.api_key = "SUA_CHAVE_API_AQUI"  # ⚠️ Nunca commitar chaves no código!

# Alternativa: usar variável de ambiente
# import os
# openai.api_key = os.environ.get("OPENAI_API_KEY")
```

### 7.3 Geração de Frases com GPT

```python
def gerar_frases_enriquecimento(insumo: str, produto: str, n_frases: int = 5) -> list:
    """
    Usa o GPT para gerar frases que demonstrem a transformação
    de um insumo em um produto final.
    """
    prompt = f"""Gere {n_frases} frases em português brasileiro que descrevam 
o processo de transformação do insumo "{insumo}" no produto final "{produto}".

Requisitos:
- Cada frase deve mencionar explicitamente o insumo e o produto.
- Variar os verbos de transformação (refinar, processar, fabricar, produzir, converter, etc.).
- Incluir contexto industrial/produtivo.
- Frases devem ter entre 15 e 40 palavras.
- Uma frase por linha, sem numeração.

Exemplos de frases esperadas:
- "O {insumo} passa por um processo de refinamento para se tornar {produto} de alta qualidade."
- "Na indústria, o {insumo} é a matéria-prima essencial para a fabricação de {produto}."
"""
  
    try:
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",  # ou "gpt-4" se disponível
            messages=[
                {"role": "system", "content": "Você é um especialista em processos industriais e cadeias de transformação de matérias-primas."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.8,
            max_tokens=500,
        )
      
        texto_resposta = response.choices[0].message.content.strip()
        frases = [f.strip() for f in texto_resposta.split("\n") if f.strip()]
        return frases
  
    except Exception as e:
        print(f"Erro na API: {e}")
        return []

# ── Pares insumo-produto para enriquecimento ──
PARES_INSUMO_PRODUTO = [
    ("petróleo", "gasolina"),
    ("petróleo", "diesel"),
    ("minério de ferro", "aço"),
    ("celulose", "papel"),
    ("algodão", "tecido"),
    ("bauxita", "alumínio"),
    ("látex", "borracha"),
    ("cana-de-açúcar", "açúcar"),
    ("cana-de-açúcar", "etanol"),
    ("soja", "óleo de soja"),
    ("silício", "chips semicondutores"),
    ("calcário", "cimento"),
    ("argila", "cerâmica"),
    ("areia", "vidro"),
    ("trigo", "farinha"),
]
```

### 7.4 Execução do Enriquecimento

```python
frases_geradas = []

for insumo, produto in PARES_INSUMO_PRODUTO:
    print(f"Gerando frases: {insumo} → {produto}...")
    frases = gerar_frases_enriquecimento(insumo, produto, n_frases=5)
  
    for frase in frases:
        frases_geradas.append({
            "texto": frase,
            "insumo": insumo,
            "produto_final": produto,
            "fonte": "GPT",
        })

df_frases_gpt = pd.DataFrame(frases_geradas)
print(f"\nTotal de frases geradas: {len(df_frases_gpt)}")
print(df_frases_gpt.head(10))
```

### 7.5 Anotação Automática das Frases Geradas

```python
def anotar_frase_gerada(frase: str, insumo: str, produto: str) -> tuple:
    """
    Gera a anotação NER automaticamente para uma frase
    onde sabemos o insumo e o produto contidos.
    """
    entities = []
  
    # Buscar o insumo na frase (case-insensitive)
    idx_insumo = frase.lower().find(insumo.lower())
    if idx_insumo >= 0:
        entities.append((idx_insumo, idx_insumo + len(insumo), "INSUMO"))
  
    # Buscar o produto na frase (case-insensitive)
    idx_produto = frase.lower().find(produto.lower())
    if idx_produto >= 0:
        entities.append((idx_produto, idx_produto + len(produto), "PRODUTO_FINAL"))
  
    return (frase, {"entities": entities})

# Anotar todas as frases geradas
dados_treino_enriquecidos = list(DADOS_TREINO_NER)  # copiar dados originais

for _, row in df_frases_gpt.iterrows():
    anotacao = anotar_frase_gerada(row["texto"], row["insumo"], row["produto_final"])
    if anotacao[1]["entities"]:  # só incluir se encontrou entidades
        dados_treino_enriquecidos.append(anotacao)

print(f"Dados de treino antes: {len(DADOS_TREINO_NER)}")
print(f"Dados de treino depois do enriquecimento: {len(dados_treino_enriquecidos)}")
```

> **💡 Dica**: Após o enriquecimento, retreine o modelo NER com o dataset expandido para obter melhores resultados.

---

## 8. Etapa 5 — Clusterização com K-Means (Dependências Sintáticas)

> **Requisito obrigatório**: Aplicação do algoritmo K-Means focado em agrupar as dependências sintáticas do texto.

### 8.1 Geração de Features a partir das Dependências Sintáticas

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np

# ── Extrair dependências sintáticas de todo o corpus ──
def extrair_features_sintaticas(texto: str) -> str:
    """
    Gera uma representação textual das dependências sintáticas
    para ser usada como feature na clusterização.
  
    Formato: "token1_DEP_head1 token2_DEP_head2 ..."
    """
    doc = nlp_full(texto)
    deps = []
    for token in doc:
        if token.dep_ != "punct":  # ignorar pontuação
            deps.append(f"{token.pos_}_{token.dep_}_{token.head.pos_}")
    return " ".join(deps)

# Gerar features para todo o corpus
df_textos["deps_sintaticas"] = df_textos["texto_limpo"].apply(extrair_features_sintaticas)

print("Exemplo de features sintáticas:")
print(df_textos["deps_sintaticas"].iloc[0][:200])
```

### 8.2 Vetorização com TF-IDF

```python
# Vetorizar as dependências sintáticas usando TF-IDF
vectorizer_deps = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1, 3),  # unigramas a trigramas de padrões sintáticos
    min_df=2,
    lowercase=True,
)

X_deps = vectorizer_deps.fit_transform(df_textos["deps_sintaticas"])
print(f"Matriz TF-IDF de dependências: {X_deps.shape}")
```

### 8.3 Seleção do Número Ótimo de Clusters

```python
# ── Método do Cotovelo + Silhouette Score ──
RANDOM_STATE = 42
MIN_K = 2
MAX_K = 10

max_k_ajustado = min(MAX_K, len(df_textos) - 1)

resultados_silhouette = []
inertias = []

for k in range(MIN_K, max_k_ajustado + 1):
    kmeans_tmp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init="auto")
    labels_tmp = kmeans_tmp.fit_predict(X_deps.toarray())
    score = silhouette_score(X_deps, labels_tmp)
    inertias.append(kmeans_tmp.inertia_)
    resultados_silhouette.append({"k": k, "silhouette": score, "inertia": kmeans_tmp.inertia_})
    print(f"  k={k}: silhouette={score:.4f}, inércia={kmeans_tmp.inertia_:.2f}")

# Escolher o melhor k
df_silhouette = pd.DataFrame(resultados_silhouette)
best_k = df_silhouette.loc[df_silhouette["silhouette"].idxmax(), "k"]
print(f"\nMelhor k por silhouette: {best_k}")
```

### 8.4 Treinamento Final do K-Means

```python
# Treinar KMeans com o melhor k
kmeans_final = KMeans(n_clusters=int(best_k), random_state=RANDOM_STATE, n_init="auto")
df_textos["cluster_deps"] = kmeans_final.fit_predict(X_deps.toarray())

print("Distribuição dos clusters de dependências sintáticas:")
print(df_textos["cluster_deps"].value_counts().sort_index())
```

---

## 9. Etapa 6 — Visualização com t-SNE / DBSCAN

> **Requisito obrigatório**: Visualização gráfica das operações do K-Means utilizando t-SNE ou DBSCAN.

### 9.1 Visualização com t-SNE

```python
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns

# ── t-SNE sobre as features de dependências sintáticas ──
n_samples = X_deps.shape[0]
perplexity = min(30, max(5, (n_samples - 1) // 3))

tsne = TSNE(
    n_components=2,
    perplexity=perplexity,
    learning_rate="auto",
    init="random",
    random_state=RANDOM_STATE,
    n_iter=1000,
)

X_tsne = tsne.fit_transform(X_deps.toarray())

# ── Gráfico ──
plt.figure(figsize=(12, 8))
scatter = plt.scatter(
    X_tsne[:, 0], X_tsne[:, 1],
    c=df_textos["cluster_deps"],
    cmap="viridis",
    alpha=0.7,
    s=50,
    edgecolors="white",
    linewidths=0.5,
)
plt.colorbar(scatter, label="Cluster")
plt.xlabel("t-SNE Dimensão 1", fontsize=12)
plt.ylabel("t-SNE Dimensão 2", fontsize=12)
plt.title("Clusterização K-Means das Dependências Sintáticas\n(visualização t-SNE)", fontsize=14)
plt.tight_layout()
plt.savefig("tsne_clusters_dependencias.png", dpi=150, bbox_inches="tight")
plt.show()
```

### 9.2 Visualização / Validação com DBSCAN

```python
from sklearn.cluster import DBSCAN

# ── DBSCAN como comparação / validação ──
dbscan = DBSCAN(eps=0.5, min_samples=5, metric="cosine")
labels_dbscan = dbscan.fit_predict(X_deps.toarray())

n_clusters_dbscan = len(set(labels_dbscan)) - (1 if -1 in labels_dbscan else 0)
n_noise = list(labels_dbscan).count(-1)
print(f"DBSCAN encontrou {n_clusters_dbscan} clusters e {n_noise} pontos de ruído.")

# ── Gráfico comparativo: K-Means vs DBSCAN ──
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# K-Means
axes[0].scatter(
    X_tsne[:, 0], X_tsne[:, 1],
    c=df_textos["cluster_deps"],
    cmap="viridis", alpha=0.7, s=50,
    edgecolors="white", linewidths=0.5,
)
axes[0].set_title("K-Means (Dependências Sintáticas)", fontsize=13)
axes[0].set_xlabel("t-SNE Dim 1")
axes[0].set_ylabel("t-SNE Dim 2")

# DBSCAN
scatter_db = axes[1].scatter(
    X_tsne[:, 0], X_tsne[:, 1],
    c=labels_dbscan,
    cmap="tab10", alpha=0.7, s=50,
    edgecolors="white", linewidths=0.5,
)
axes[1].set_title("DBSCAN (Comparação)", fontsize=13)
axes[1].set_xlabel("t-SNE Dim 1")
axes[1].set_ylabel("t-SNE Dim 2")

plt.tight_layout()
plt.savefig("comparacao_kmeans_dbscan.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

## 10. Etapa 7 — Visualizações Complementares

### 10.1 Gráfico de Silhouette Score por k

```python
plt.figure(figsize=(8, 5))
plt.plot(df_silhouette["k"], df_silhouette["silhouette"], "bo-", linewidth=2, markersize=8)
plt.axvline(x=best_k, color="r", linestyle="--", label=f"Melhor k = {best_k}")
plt.xlabel("Número de Clusters (k)", fontsize=12)
plt.ylabel("Silhouette Score", fontsize=12)
plt.title("Seleção do Número de Clusters — Silhouette Score", fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("silhouette_score.png", dpi=150, bbox_inches="tight")
plt.show()
```

### 10.2 Método do Cotovelo (Elbow Method)

```python
plt.figure(figsize=(8, 5))
plt.plot(df_silhouette["k"], df_silhouette["inertia"], "rs-", linewidth=2, markersize=8)
plt.xlabel("Número de Clusters (k)", fontsize=12)
plt.ylabel("Inércia", fontsize=12)
plt.title("Método do Cotovelo (Elbow Method)", fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("elbow_method.png", dpi=150, bbox_inches="tight")
plt.show()
```

### 10.3 Distribuição de Entidades por Tipo

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Barras por label
df_entidades["label"].value_counts().plot(
    kind="bar", ax=axes[0], color=["#2ecc71", "#e74c3c"], edgecolor="black"
)
axes[0].set_title("Distribuição de Entidades por Tipo", fontsize=13)
axes[0].set_xlabel("Tipo de Entidade")
axes[0].set_ylabel("Frequência")
axes[0].tick_params(axis="x", rotation=0)

# Top 10 entidades mais frequentes
df_entidades["entidade"].value_counts().head(10).plot(
    kind="barh", ax=axes[1], color="#3498db", edgecolor="black"
)
axes[1].set_title("Top 10 Entidades Mais Frequentes", fontsize=13)
axes[1].set_xlabel("Frequência")
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig("distribuicao_entidades.png", dpi=150, bbox_inches="tight")
plt.show()
```

### 10.4 Mapa de Calor das Dependências Sintáticas por Cluster

```python
# Criar tabela cruzada: dependência × cluster
from collections import Counter

deps_por_cluster = {}
for cluster_id in sorted(df_textos["cluster_deps"].unique()):
    textos_cluster = df_textos[df_textos["cluster_deps"] == cluster_id]["deps_sintaticas"]
    all_deps = " ".join(textos_cluster).split()
    deps_por_cluster[f"Cluster {cluster_id}"] = Counter(all_deps)

# Top 15 dependências mais comuns
all_deps_global = Counter()
for c in deps_por_cluster.values():
    all_deps_global.update(c)

top_deps = [dep for dep, _ in all_deps_global.most_common(15)]

# Montar matriz para heatmap
heatmap_data = pd.DataFrame(
    {cluster: {dep: deps_por_cluster[cluster].get(dep, 0) for dep in top_deps}
     for cluster in deps_por_cluster}
)

plt.figure(figsize=(12, 6))
sns.heatmap(heatmap_data, annot=True, fmt="d", cmap="YlOrRd", linewidths=0.5)
plt.title("Padrões de Dependências Sintáticas por Cluster", fontsize=14)
plt.xlabel("Cluster")
plt.ylabel("Padrão Sintático (POS_DEP_HEAD_POS)")
plt.tight_layout()
plt.savefig("heatmap_deps_cluster.png", dpi=150, bbox_inches="tight")
plt.show()
```

### 10.5 Visualização PCA (Complementar ao t-SNE)

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_deps.toarray())

plt.figure(figsize=(10, 7))
for cluster_id in sorted(df_textos["cluster_deps"].unique()):
    mask = df_textos["cluster_deps"] == cluster_id
    plt.scatter(
        X_pca[mask, 0], X_pca[mask, 1],
        label=f"Cluster {cluster_id}", alpha=0.7, s=50,
        edgecolors="white", linewidths=0.5,
    )
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variância explicada)", fontsize=12)
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variância explicada)", fontsize=12)
plt.title("Clusterização K-Means — Visualização PCA", fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("pca_clusters.png", dpi=150, bbox_inches="tight")
plt.show()
```

### 10.6 Grafo de Relações Insumo → Produto

```python
import networkx as nx

# Construir grafo de relações insumo → produto encontradas no corpus
G = nx.DiGraph()

# A partir das entidades extraídas, buscar pares insumo-produto no mesmo texto
for texto_id in df_entidades["texto_id"].unique():
    ents_texto = df_entidades[df_entidades["texto_id"] == texto_id]
    insumos = ents_texto[ents_texto["label"] == "INSUMO"]["entidade"].tolist()
    produtos = ents_texto[ents_texto["label"] == "PRODUTO_FINAL"]["entidade"].tolist()
  
    for ins in insumos:
        for prod in produtos:
            if G.has_edge(ins, prod):
                G[ins][prod]["weight"] += 1
            else:
                G.add_edge(ins, prod, weight=1)

if G.number_of_edges() > 0:
    plt.figure(figsize=(14, 10))
    pos = nx.spring_layout(G, k=2, seed=42)
  
    # Cor dos nós: verde para insumos, vermelho para produtos
    node_colors = []
    for node in G.nodes():
        if node in df_entidades[df_entidades["label"] == "INSUMO"]["entidade"].values:
            node_colors.append("#2ecc71")
        else:
            node_colors.append("#e74c3c")
  
    weights = [G[u][v]["weight"] for u, v in G.edges()]
  
    nx.draw(
        G, pos,
        with_labels=True,
        node_color=node_colors,
        node_size=2000,
        font_size=9,
        font_weight="bold",
        edge_color="#7f8c8d",
        width=[w * 0.5 for w in weights],
        arrows=True,
        arrowsize=20,
        connectionstyle="arc3,rad=0.1",
    )
  
    plt.title("Grafo de Relações: Insumos → Produtos Finais", fontsize=16)
    plt.tight_layout()
    plt.savefig("grafo_insumo_produto.png", dpi=150, bbox_inches="tight")
    plt.show()
else:
    print("⚠️ Nenhuma relação insumo-produto encontrada para construir o grafo.")
```

---

## 11. Estrutura Sugerida do Notebook Final

```
Notebook: cadeia_transformacao_projeto_final.ipynb
│
├── Célula 1:  Instalação de dependências
├── Célula 2:  Verificação do ambiente (Python, CUDA, GPU)
├── Célula 3:  Imports
│
├── ── SEÇÃO 1: BASE DE DADOS ──
├── Célula 4:  Download do dataset dl-2024
├── Célula 5:  Carregamento com tratamento de charset (latin-1)
├── Célula 6:  Preparação do corpus de texto
│
├── ── SEÇÃO 2: PROCESSAMENTO NLP ──
├── Célula 7:  Carregamento do spaCy + expansão de vocabulário
├── Célula 8:  Análise POS (Part of Speech) com exemplos
├── Célula 9:  Demonstração de dependências sintáticas
│
├── ── SEÇÃO 3: NER CUSTOMIZADO ──
├── Célula 10: Dados de treino (INSUMO / PRODUTO_FINAL)
├── Célula 11: Treinamento do NER com spaCy
├── Célula 12: Extração NER + dependências sintáticas
├── Célula 13: Mapeamento métrico (caracteres, posições, índices)
│
├── ── SEÇÃO 4: ENRIQUECIMENTO COM GPT ──
├── Célula 14: Geração de frases contextuais via GPT
├── Célula 15: Anotação automática das frases geradas
├── Célula 16: Re-treinamento do NER com base enriquecida
│
├── ── SEÇÃO 5: CLUSTERIZAÇÃO ──
├── Célula 17: Geração de features de dependências sintáticas
├── Célula 18: Vetorização TF-IDF das dependências
├── Célula 19: Seleção do k ótimo (Silhouette + Elbow)
├── Célula 20: Treinamento final do K-Means
│
├── ── SEÇÃO 6: VISUALIZAÇÕES ──
├── Célula 21: t-SNE dos clusters de dependências
├── Célula 22: DBSCAN comparativo
├── Célula 23: PCA complementar
├── Célula 24: Distribuição de entidades
├── Célula 25: Heatmap deps × clusters
├── Célula 26: Grafo insumo → produto
├── Célula 27: Silhouette Score e Elbow
│
├── ── SEÇÃO 7: EXPORTAÇÃO ──
├── Célula 28: Salvar resultados em CSV
└── Célula 29: Conclusões e análise final
```

---

## 12. Referência ao Notebook de Aula

O arquivo `transformers-aula-base.ipynb` presente neste ambiente é o notebook utilizado como base durante a aula. Ele contém:

| Seção do Notebook de Aula     | Utilidade para o Projeto                                               |
| ------------------------------- | ---------------------------------------------------------------------- |
| Transformers / Self-Attention   | Referência teórica — não precisa ser replicado                     |
| BERT / BERTimbau                | Referência para embeddings (se usar BERTimbau)                        |
| NER com spaCy (células 93-108) | **Referência direta** — adaptar para INSUMO / PRODUTO_FINAL    |
| K-Means + PCA/t-SNE (109-119)   | **Referência direta** — adaptar para dependências sintáticas |
| Exportação CSV (célula 120)  | Reutilizar estrutura de exportação                                   |

> **⚠️ Atenção**: O notebook de aula é mais **didático** do que **prático**. Para o projeto final, ele é **bastante incompleto**. Deve ser usado como referência, mas **não depender dele**. Especificamente:
>
> - O NER de aula usa labels como `MACHINE`, `MATERIAL`, `PROCESS` — o projeto exige `INSUMO` e `PRODUTO_FINAL`.
> - A clusterização de aula usa embeddings BERTimbau — o projeto exige clusterização das **dependências sintáticas**.
> - Não há enriquecimento com GPT no notebook de aula.
> - Não há mapeamento métrico de entidades no notebook de aula.

---

## 13. Checklist de Entrega

Use esta checklist para garantir que todos os requisitos obrigatórios foram atendidos:

### Ambiente

- [ ] Python 3.12
- [ ] CUDA configurado e compatível com Python 3.12
- [ ] Dataset `dl-2024` do Kaggle carregado corretamente

### Processamento de Texto e NLP

- [ ] Tratamento correto de charset (`latin-1` → `UTF-8`) no pipeline
- [ ] Biblioteca spaCy utilizada (modelo `pt_core_news_lg`)
- [ ] Novos vocabulários adicionados para POS (insumos e produtos)
- [ ] Extração de NER com labels `INSUMO` e `PRODUTO_FINAL`
- [ ] NER **combinado** com dependências sintáticas do texto
- [ ] Mapeamento métrico: contagem de caracteres e posição exata (índices) de cada entidade

### Enriquecimento de Dados

- [ ] Geração de frases contextuais (insumo → produto)
- [ ] Uso do GPT para automação do enriquecimento
- [ ] Base de treino do NER expandida com as frases geradas

### Clusterização e Visualização

- [ ] K-Means aplicado às **dependências sintáticas** do texto
- [ ] Visualização gráfica com **t-SNE** e/ou **DBSCAN**
- [ ] Visualizações complementares (PCA, distribuição de entidades, grafos, etc.)

### Qualidade Geral

- [ ] Código documentado com comentários claros
- [ ] Resultados exportados em CSV
- [ ] Análise/conclusão sobre os clusters encontrados
- [ ] Notebook executa de ponta a ponta sem erros

---

> **Última atualização**: 30 de junho de 2026

