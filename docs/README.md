# GENIAC

- プロトタイプ 650/1000 for model itself

- 提案書 350/1000 for software design

## Architecture

![arch](https://github.com/ku-nlp/geniac/blob/main/docs/arch.png?raw=true)

## Infra

gRPC + Kubernetes services 

## Symbols

`N_candidates`: the number of candidates. For instance, 160.

`mMax_Para`: corresponds to `mMax` in slides. It means 
$$|\{p|p\in D, |D|\le\text{mMax}\}| \le \text{mMaxPara}$$


## Core Scenes

> Web contents' problem is left. I don't know how to handle it.  (crawled + extracted) OR (online search) ?

Cold start 

- Tasks: Handle 4M static docs

- Attributes: Offline & High Throughput - I/O bound
- Tech Stack: Rust(opt. for xml analysis) + Python + PySpark(?) for xml storage + neo4j as Vector DB/Graph DB

Retrieval

- Task: BM25 & ANN, return `N_candidates` candidates
- Attributes: Online & I/O bound & High Concurrency & Low Lantency
- Tech Stack: Golang +  RRF(supported by weaviate)

Ranking

- Task: `Score(alpha,candidates)`, return `mMax_Para` paragraphs -> inverted index -> `mMax` docs.
-  Attributes: Online & CPU/GPU bound & High Concurrency & Low Lantency
- Tech Stack: Python + PyTorch implemented transformer(I think it's better than MaskNet solution)



LLM:

- Task: `LLM(alpha,candidates,docs)`
- Attributes: Online Inference & GPU bound & Long Context Length & Japanese Understanding
- Tech Stack: LLM-jp w. (context length boost OR chunked) & reasoning FT



## Other Scenes

Monitor Part: 

1. VictoriaMetrics + Promethus Scraper
2. Grafana

Message Queue for task scheduling

1. Kafka


(other parts ...)

## Interaction Design

Seq Diagram 0: Cold Start

```mermaid
sequenceDiagram
    participant DS as Data Sources
    participant DI as Data Ingestion Service
    participant EM as Embedding Model
    participant VDB as Vector Database
    participant GDB as Graph Database

    DI->>DS: 1. Fetch Raw Documents
    loop For Each Document
        DI->>DI: 2. Structure-Aware Chunking <br> (e.g., by paragraph, claim)
        loop For Each Chunk
            DI->>EM: 3. Generate Dense Vector
            par Handle Vector
              EM->>GDB: 4.1 Update Graph
              EM->>DI: 4.2 Return Dense Vector
            end
            DI->>DI: 5. Calculate Sparse Vector (BM25)
            DI->>VDB: 6. Index Chunk <br> (Text, Metadata, Dense & Sparse Vectors)
            VDB-->>DI: 7. Confirm Write
        end
    end
```

Seq Diagram 1: Online Search + Text Generation

```mermaid
sequenceDiagram
    participant User
    participant API as API Gateway
    participant VDB as Vector Database
    participant GDB as Graph Database
    participant RR as Reranker Service
    participant GEN as Generator Service
    participant LLM as Large Language Model
    

    User->>API: 1. Upload Patent Application
    API->>API: 2. Build Query (from Claim 1, etc.)
    
    API->>VDB: 3. Hybrid Search (Dense Vector + Keywords)
    VDB-->>API: 4. Return Ranked Lists (Dense & Sparse)
    API->>API: 5. Fuse Results (RRF) & Get Top-M Seeds
    API->>GDB: 6. Feed Top-M Seeds
    GDB-->>API: 7. Get Top-K Relevant Paragraphs

    API->>RR: 8. Rerank Top-K Paragraphs with Query
    RR-->>API: 9. Return Reranked List with Scores
    API->>API: 10. Select Top-N Paragraphs

    API->>API: 11. Assemble Final Context (Full Docs of Top-N)
    API->>GEN: 12. Send Prompt (Query + Final Context)
    GEN->>LLM: 13. Call LLM API
    LLM-->>GEN: 14. Return Generated Analysis
    GEN-->>API: 15. Forward Analysis
    API-->>User: 16. Return Structured Output
```

Seq Diagram 2: Insert New Doc(Opt. User -> Kafka -> API Gateway)

```mermaid
sequenceDiagram
    participant User
    participant API as API Gateway
    participant DI as Data Ingestion Service
    participant EM as Embedding Model
    participant VDB as Vector Database
    participant GDB as Graph Database
    
		User->>API: 0. Request to Insert New Article
    API->>DI: 1. New Article
    DI->>DI: 2. Apply Structure-Aware Chunking
    
    loop For Each Chunk in the Article
        DI->>EM: 3. Generate Dense Vector
        par Handle Vector
              EM->>GDB: 4.1 Update Graph
              EM->>DI: 4.2 Return Dense Vector
        end
        
        DI->>DI: 5. Calculate Sparse Vector (BM25)
        
        DI->>VDB: 6. Index Chunk <br> (Text, Metadata, Dense & Sparse Vectors)
        VDB-->>DI: 7. Confirm Write
    end
    DI-->>API: 8. Confirm Write
     API-->>User: 9. Confirm Write
```

## Training

### Dense Embedding Model
1. `(alpha, A(x), A(y))` is provided.
2. Constrcut positive & negative samples on the datasets.
3. Train `Dense Embedding Model` as a `bi-encoder` with those pairs in order to maximize the distance between representation vectors of negative examples and minimize the distance between of positive examples. 
4. `InfoNCE`:
 

### Ranking Model

1. `(alpha, A(x), A(y))` is provided.
2. Use a STRONG LLM to create the pesudo label of relavance score $\in[0,1]$
3. Train `Ranking Model` as a `cross-encoder` with MSE

### LLM

1. Continue pretraining on unlabeled docs to learn the basic concepts of patent?
2. Enhance the reasoning ability of analysing the relation between $(\alpha, \text{relevant docs})$.
    - LLM as judge

Problems:

- Long Context
- No labeled data for reasoning part, need human experts to do evaluation