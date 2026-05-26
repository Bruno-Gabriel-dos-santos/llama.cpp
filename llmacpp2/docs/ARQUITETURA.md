# LLMaCPP2 — Arquitetura de Otimização

## Visão Geral

LLMaCPP2 é uma camada de otimização sobre o llama.cpp que implementa dois sistemas:

### 1. Sistema de Deduplicação de Blocos (Block Dedup Map)

**Problema:** Modelos LLM armazenam bilhões de parâmetros como tensores quantizados. Muitos
blocos de dados (chunks de bytes) são idênticos ou quase idênticos entre diferentes
tensores e camadas.

**Solução:** Em vez de manter N cópias de um bloco idêntico de bytes na memória,
armazena-se **uma única cópia** e todas as referências apontam para o mesmo endereço.

```
ANTES (llama.cpp original):
┌──────────┐  ┌──────────┐  ┌──────────┐
│ Bloco A  │  │ Bloco A  │  │ Bloco A  │   = 3x memória
│ (cópia1) │  │ (cópia2) │  │ (cópia3) │
└──────────┘  └──────────┘  └──────────┘

DEPOIS (llmacpp2):
┌──────────┐
│ Bloco A  │  ← endereço único
│ (única)  │
└──────────┘
     ↑  ↑  ↑
     │  │  └── ref tensor 3
     │  └───── ref tensor 2
     └──────── ref tensor 1

Mapa: hash(bloco) → endereço_memória
```

**Funcionamento:**
1. Ao carregar o modelo GGUF, os dados de cada tensor são divididos em blocos de tamanho fixo (ex: 256 bytes, alinhado com o bloco de quantização)
2. Cada bloco recebe um hash (XXH3 de 64 bits para velocidade)
3. Se o hash já existe no mapa → reutiliza o endereço existente
4. Se é novo → aloca memória e salva no mapa
5. Os tensores são reconstruídos como arrays de ponteiros para blocos

### 2. Sistema de Resultados Pré-Processados (PreCompute Cache)

**Problema:** Muitas operações de inferência (multiplicação de matrizes, atenção) produzem
resultados que se repetem para entradas similares.

**Solução:** Cache chave→resultado baseado no endereço do bloco de pesos + hash do input.

```
┌─────────────────────────────────────────────┐
│            PreCompute Cache                  │
│                                              │
│  Chave = (endereço_bloco_peso, hash_input)   │
│  Valor = resultado_computado                 │
│                                              │
│  Lookup: O(1) via hash map                   │
│  Miss: computa normalmente e armazena        │
│  Hit: retorna resultado direto               │
└─────────────────────────────────────────────┘
```

**Funcionamento:**
1. Antes de cada operação mat-mul, gera chave = (ptr_peso, hash_input_tokens)
2. Busca no cache
3. Se HIT → pula computação, usa resultado cachado
4. Se MISS → computa, armazena resultado, continua

## Estrutura de Arquivos

```
llmacpp2/
├── include/
│   ├── dedup_block_map.h     # API de deduplicação
│   ├── precompute_cache.h    # API de cache pré-processado
│   └── llmacpp2.h            # Header principal unificado
├── src/
│   ├── dedup_block_map.cpp   # Implementação deduplicação
│   ├── precompute_cache.cpp  # Implementação cache
│   ├── model_loader_v2.cpp   # Loader modificado com dedup
│   └── llmacpp2_main.cpp     # Ponto de entrada / demo
├── tests/
│   ├── test_dedup.cpp        # Testes de deduplicação
│   └── test_cache.cpp        # Testes de cache
├── docs/
│   └── ARQUITETURA.md        # Este documento
└── CMakeLists.txt            # Build
```

## Fluxo de Carregamento Modificado

```
llama_model_load_from_file()
  ↓
llama_model_loader() ← parse GGUF normalmente
  ↓
init_mappings() ← mmap do arquivo
  ↓
load_all_data_v2() ← NOVO: intercept aqui
  ↓
  Para cada tensor:
    ├── divide em blocos de DEDUP_BLOCK_SIZE
    ├── hash cada bloco (XXH3)
    ├── consulta dedup_map
    │   ├── EXISTE → aponta para bloco existente
    │   └── NOVO   → aloca, copia, registra no mapa
    └── monta tensor virtual com ponteiros para blocos
  ↓
PreCompute Cache inicializado (vazio)
  ↓
Inferência:
  Para cada mat_mul(peso, input):
    ├── chave = make_key(peso->data, hash(input))
    ├── cache.lookup(chave)
    │   ├── HIT  → retorna resultado cachado
    │   └── MISS → computa, cache.store(chave, resultado)
    └── continua pipeline
```

## Métricas Esperadas

| Métrica                | Original | Com Dedup | Com Dedup+Cache |
|------------------------|----------|-----------|-----------------|
| Uso de RAM (7B Q4_0)   | ~4 GB    | ~2-3 GB*  | ~2-3 GB + cache |
| Tempo 1º token         | Normal   | +5% load  | +5% load        |
| Tempo tokens seguintes | Normal   | Normal    | -20-50%*        |

*Depende do grau de duplicação real nos pesos do modelo e da taxa de cache hit.
