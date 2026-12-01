# EP2 — MAC0219: Equação de calor com CUDA

Solução da equação de Laplace em 2D (calor em estado estacionário) por diferenças finitas, numa sala de 10 m × 10 m com paredes a 20 °C e uma lareira a 100 °C (de x = 3 m a x = 7 m na parede superior).

- **Tarefa 1 — Sequencial:** `initialize` e `jacobi_iteration` em C, mais Gauss-Seidel na CPU.
- **Tarefa 2 — CUDA:** Jacobi na GPU com blocos e grade 2D, validação contra a CPU e medição de tempo com eventos CUDA.
- **Tarefa 3 — Corpo quente:** um corpo a 37 °C fixos no centro da sala, e comparação de desempenho com a Tarefa 2.

O enunciado completo está em [`docs/enunciado.pdf`](docs/enunciado.pdf).

## Organização

| Arquivo | Tarefa | Responsável | Estado |
|---|---|---|---|
| `heat.c` | T1: sequencial (Jacobi e Gauss-Seidel) | Pessoa 1 | esqueleto fornecido |
| `heat_cuda.cu` | T2: CUDA, sem corpo | Pessoa 2 | a fazer |
| `Makefile` | compila os três programas | Pessoa 2 | fornecido (só `heat`) |
| `heat_body.cu` | T3: cópia de `heat_cuda.cu` com o corpo | Pessoa 3 | a fazer |
| `experimentos.sh` | roda as configurações e gera o CSV | Pessoa 3 | a fazer |
| `analise.py` | medianas, speedups, tabelas e gráficos | Pessoa 3 | a fazer |
| `show_room.py` | gera o mapa de calor a partir do `room.txt` | — | fornecido, não alterar |

O plano do grupo está em [`docs/plano_EP2_pessoas.md`](docs/plano_EP2_pessoas.md) (resumo) e [`docs/plano_EP2.md`](docs/plano_EP2.md) (versão detalhada, com contratos e critérios de aceite, para colar num agente de código).

## Como compilar e rodar

```bash
make                 # compila
./heat 100 1000      # n = 100 pontos, 1000 iterações; gera room.txt
python3 show_room.py # mostra o mapa de calor (precisa de numpy e matplotlib)
make clean
```

Programas CUDA (quando prontos), conforme o plano:

```
./heat       n iter [--gs]
./heat_cuda  n iter t b [--no-cpu] [--room]
./heat_body  n iter t b [--no-cpu] [--room]
```

## ⚠️ Diferenças entre o `heat.c` fornecido e o plano

O plano manda seguir o `heat.c` fornecido quando houver conflito. Antes de começar, o grupo precisa decidir sobre estes pontos:

1. **Matriz 2D, não vetor 1D.** O `heat.c` usa `double **h` (vetor de ponteiros para linhas), com `initialize(double **h, int n)` e `jacobi_iteration(double **h, double **g, int n, int iter_limit)`. O plano supõe um vetor 1D com `IDX(i, j)`. Para a GPU, um vetor 1D contíguo continua sendo o mais simples; as funções do contrato (`jacobi_cpu`, `compare`, …) podem ser adaptadas ou converter entre os formatos.
2. **Orientação da lareira.** O comentário do `heat.c` diz que o `show_room.py` usa `origin="lower"`, ou seja, **a linha `n - 1` aparece no topo da imagem**. O plano coloca a lareira na linha `i = 0`; para o mapa sair igual ao do enunciado, a lareira deve ficar na linha `i = n - 1` (e o teste à mão passa a olhar os pontos `(n-2, 6)` e `(n-3, 6)`).
3. **Constantes inteiras.** `FIREPLACE_START`, `FIREPLACE_END` e `ROOM_SIZE` são inteiros (3, 7, 10); cuidado com divisões inteiras ao converter metros em índices.
4. **Saída do `heat`.** O `main` fornecido imprime `Tempo de execução: ... segundos` no `stdout` e sempre grava o `room.txt`.

## Entrega

- **PDF** organizado por Tarefa 1, 2 e 3, com cada subitem identificado.
- **ZIP** com `heat.c`, `heat_cuda.cu`, `heat_body.cu`, `Makefile`, `experimentos.sh`, `analise.py` e `show_room.py`.
