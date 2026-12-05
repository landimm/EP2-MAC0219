# MAC0219 — EP2: Equação de calor com CUDA — Plano do grupo

> **Como usar este arquivo**
>
> - **Pessoas:** leiam tudo. Para trabalhar com um agente de código, colem este arquivo inteiro e escrevam, por exemplo: *"Sou a Pessoa 2. Faça a minha parte."*
> - **Agente:** leia as seções 1 a 4 (contexto, regras, decisões e contratos) e depois **só a seção da pessoa** que está falando com você. As seções 1 a 4 valem para todos e não devem ser alteradas.

---

## 1. Contexto (resumo do enunciado)

O EP resolve a equação de Laplace em 2D (calor em estado estacionário) por diferenças finitas. Cada ponto interno é atualizado como a média dos 4 vizinhos:

```
novo[i][j] = 0.25 * (h[i-1][j] + h[i+1][j] + h[i][j-1] + h[i][j+1])
```

A **iteração de Jacobi** usa duas matrizes: lê da antiga e escreve na nova. Os pontos da borda têm temperatura fixa e nunca são recalculados. O número de iterações é fixo e vem da linha de comando.

**O quarto:** um quadrado de 10 m × 10 m.
- As paredes ficam a **20 °C**.
- Uma **lareira a 100 °C** ocupa 4 m centrais da parede superior, de x = 3 m a x = 7 m.

**Tarefa 1 — Sequencial.** Completar `initialize` e `jacobi_iteration` no `heat.c` fornecido.
- O programa lê `n` e o número de iterações da linha de comando.
- Ele gera `room.txt`, que o `show_room.py` (fornecido, usa matplotlib) transforma em mapa de calor.
- A figura de referência do enunciado usa n = 100 e 1.000 iterações. Nela, o centro da sala fica escuro (cerca de 3 °C) e as paredes ficam vermelho-escuras (20 °C).

**Tarefa 2 — CUDA.** Uma cópia da Tarefa 1 que paraleliza o cálculo com CUDA e:
- tem uma rotina que calcula **só no host** (CPU);
- tem código que **verifica se CPU e GPU dão o mesmo resultado**;
- recebe pela linha de comando o número de threads por bloco (`t`) e de blocos na grade (`b`), com **blocos e grade bidimensionais**;
- **mede o tempo** da CPU e da GPU, usando **eventos CUDA** para a cópia host→device, o cálculo e a cópia device→host;
- é testada com **pelo menos 8 combinações** de `t`, `b` e `n`, com iterações fixas, para calcular o speedup em relação ao sequencial.
- O enunciado diz ainda que, para calcular speedups, a versão sequencial deveria usar a **iteração de Gauss-Seidel** (atualização no lugar), que converge mais rápido.

**Tarefa 3 — Corpo quente.** Uma cópia da Tarefa 2 com um corpo a **37 °C fixos**, numa posição fixa e de tamanho adequado.
- A temperatura **não é calculada** nas células do corpo.
- Comparar com a Tarefa 2, calcular o speedup e observar o que acontece com o desempenho.

**Entrega:**
- um **PDF** com cada tarefa e subtarefa claramente identificada, mostrando que foi cumprida, com dificuldades, ideias, capturas de tela e conclusões dos experimentos;
- um **ZIP** com todo o código (`.c`, `.cu`, `Makefile`, scripts).

---

## 2. Regras para agentes

1. **Leia o `heat.c` e o `show_room.py` fornecidos antes de escrever código.**
   - Se eles contradisserem alguma decisão da seção 3 (tamanho da malha, tipo numérico, formato do `room.txt`, assinaturas), **pare e avise a pessoa**. Não escolha sozinho.
   - Mantenha as assinaturas e o formato de saída que já existirem no `heat.c`.
2. **Mexa só nos arquivos da sua pessoa** (ver a tabela da seção 3). Se precisar de algo de outra parte que ainda não existe, use um *stub* provisório com a mesma assinatura da seção 4 e avise.
3. **Não faça commit, push nem PR** sem a pessoa pedir.
4. **Não mude as decisões nem os contratos** das seções 3 e 4. Se achar que um deles está errado, explique para a pessoa em vez de alterar.
5. Ao terminar, informe o que foi testado e como, e marque quais critérios de aceite da sua seção foram cumpridos.

---

## 3. Decisões do grupo

### Arquivos e responsáveis

| Arquivo | Tarefa | Responsável |
|---|---|---|
| `heat.c` | T1: sequencial (Jacobi e Gauss-Seidel) | Pessoa 1 |
| `heat_cuda.cu` | T2: CUDA, sem corpo | Pessoa 2 |
| `Makefile` | compila os três programas | Pessoa 2 |
| `heat_body.cu` | T3: cópia de `heat_cuda.cu` com o corpo | Pessoa 3 |
| `experimentos.sh` | roda as configurações e gera o CSV | Pessoa 3 |
| `analise.py` | medianas, speedups, tabelas e gráficos | Pessoa 3 |
| `show_room.py` | fornecido, não alterar | — |

Cada programa é **independente**: as funções de CPU são copiadas para os `.cu`, sem header compartilhado. Só a Pessoa 2 e a Pessoa 3 precisam de GPU NVIDIA.

### Malha

Seguimos o `heat.c` fornecido. Se ele deixar livre:

- A malha tem **n × n pontos contando as bordas**, num **vetor 1D**: `#define IDX(i, j) ((i) * n + (j))`.
- `i` é a linha. A linha `i = n-1` é a parede superior (lareira) e `i = 0` é a inferior.
- `j` é a coluna (eixo x). A coluna `j = 0` é a parede esquerda e `j = n-1` é a direita.
- O ponto `(i, j)` fica em `x = j * 10.0 / (n - 1)` e `y_do_topo = (n - 1 - i) * 10.0 / (n - 1)`, em metros.
- **Lareira:** os pontos da linha `i = n-1` com `3.0 <= x <= 7.0`.
- Os pontos internos são `1 <= i, j <= n-2`.

### Temperaturas e tipo numérico

- Paredes a 20 °C, lareira a 100 °C e **interior inicial a 0 °C**. Os 0 °C reproduzem a figura do enunciado, em que o centro fica mais frio que as paredes.
- **Tipo:** o mesmo do `heat.c`. Se for livre, `double`.
- **Tolerância do verificador:** `1e-9` com `double`, ou `1e-3` com `float`.

### Linha de comando

```
./heat       n iter [--gs]
./heat_cuda  n iter t b [--no-cpu] [--room]
./heat_body  n iter t b [--no-cpu] [--room]
```

- `--gs` (no `heat`): usa Gauss-Seidel em vez de Jacobi.
- `t`: o bloco tem `t × t` threads, com `1 <= t <= 32` (limite de 1024 threads por bloco).
- `b`: a grade tem `b × b` blocos. `b = 0` significa automático, `ceil(n / t)`.
- `--no-cpu`: não roda as rotinas de CPU nem a validação. É usado nas repetições dos experimentos.
- `--room`: grava o `room.txt` a partir do resultado da **GPU**. Fica desligado por padrão, para não gravar arquivos enormes nos experimentos.
- Argumentos inválidos geram uma mensagem de uso no `stderr` e saída com código ≠ 0.

### Saída dos programas CUDA

**Exatamente uma linha CSV no `stdout`**, sem cabeçalho. Todo o resto vai para o `stderr`.

```
versao,n,iter,t,b,cpu_jacobi_ms,cpu_gs_ms,h2d_ms,kernel_ms,d2h_ms,max_err,max_i,max_j,ok
```

- `versao`: `semcorpo` (`heat_cuda`) ou `comcorpo` (`heat_body`).
- `b`: o valor efetivamente usado, já com o automático resolvido.
- `kernel_ms`: o tempo de **todas** as iterações na GPU, com a troca de ponteiros, entre dois eventos.
- `ok`: `1` se `max_err <= tolerância`, `0` caso contrário.
- Com `--no-cpu`: `cpu_jacobi_ms`, `cpu_gs_ms`, `max_err`, `max_i`, `max_j` e `ok` ficam **vazios**.
- Tempos em milissegundos, com 3 casas decimais.

### Medição de tempo

- **CPU:** `clock_gettime(CLOCK_MONOTONIC)`, medindo só o laço de iterações, sem a inicialização.
- **GPU:** `cudaEvent_t`, com `cudaEventSynchronize` antes de ler os tempos. Os trechos são h2d (todas as cópias para a GPU), kernel (todas as iterações) e d2h (a cópia do resultado de volta).
- **Aquecimento:** um `cudaFree(0)` no início do `main`, fora das medições, para criar o contexto antes de medir.
- Verificar erros de **toda** chamada CUDA com uma macro `CUDA_CHECK`, e chamar `cudaGetLastError()` depois dos kernels.

### Corpo quente (Tarefa 3)

- É um quadrado com `4.0 <= x <= 6.0` e `4.0 <= y_do_topo <= 6.0`, no centro da sala, a **37 °C**.
- Fica definido em metros, então escala com `n`.
- A regra fica numa única função, usada pela CPU e pelo kernel:

  ```c
  __host__ __device__ int is_body(int i, int j, int n);
  ```

### Experimentos

- Fazer tudo na mesma máquina, sempre: **[preencher — rede do IME / máquina de alguém / Colab]**.
- Anotar o modelo da CPU e da GPU (`nvidia-smi`, `lscpu`).
- **Configurações** (iterações fixas em 1.000):
  - `n ∈ {512, 1024, 2048}` × `t ∈ {8, 16, 32}` com `b = 0`: 9 combinações;
  - mais 2 com `b` pequeno de propósito, por exemplo `n=1024 t=16 b=8` e `n=2048 t=32 b=4`, para mostrar a cobertura com `b × t < n`.
- **Repetições:** cada configuração roda 3 vezes.
  - A primeira roda sem flags, com CPU e validação.
  - As outras duas rodam com `--no-cpu`.
  - Usamos a **mediana** dos tempos de GPU.
- O mesmo conjunto roda para `heat_cuda` e `heat_body`.

---

## 4. Contratos (interfaces entre as partes)

**Rotinas de CPU.** A Pessoa 1 escreve em `heat.c`, e elas são copiadas para os `.cu`:

```c
// Preenche paredes (20), lareira (100) e interior (0). O vetor h tem n*n posições.
void initialize(double *h, int n);

// Roda `iter` iterações de Jacobi. O resultado final fica em h.
// Aloca e libera internamente a matriz auxiliar.
void jacobi_cpu(double *h, int n, int iter);

// Roda `iter` iterações de Gauss-Seidel no lugar. O resultado fica em h.
void gauss_seidel_cpu(double *h, int n, int iter);

// Compara CPU e GPU ponto a ponto. Devolve 1 se max_err <= tol, 0 caso contrário.
// Preenche max_err e a posição (max_i, max_j) do maior erro absoluto.
int compare(const double *cpu, const double *gpu, int n, double tol,
            double *max_err, int *max_i, int *max_j);
```

Se o `heat.c` fornecido já tiver `initialize` e `jacobi_iteration` com outras assinaturas, mantenha as dele. As funções acima viram funções extras que reaproveitam as originais.

No `heat_body.cu`, as versões dessas funções também tratam o corpo: `initialize` coloca 37 °C nas células do corpo, e `jacobi_cpu` e `gauss_seidel_cpu` **pulam** as células em que `is_body(i, j, n)` é verdadeiro.

**Kernel** (Pessoa 2). A Pessoa 3 copia e acrescenta o corpo:

```c
// Lê de `h` e escreve em `g` só nos pontos internos.
// Usa um grid-stride loop 2D, para funcionar com qualquer b.
__global__ void jacobi_kernel(const double *h, double *g, int n);
```

O host chama o kernel `iter` vezes, trocando os ponteiros `h` ↔ `g` entre as chamadas. As duas matrizes recebem `initialize` antes da cópia para a GPU, então as bordas (e o corpo, na T3) estão nas duas.

---

## 5. Pessoa 1 — Sequencial e validação (Tarefa 1)

**Arquivo:** `heat.c`. **Precisa de GPU:** não.

### Tarefas

1. Ler o `heat.c` e o `show_room.py` fornecidos e conferir se batem com as seções 3 e 4. Avisar o grupo se houver diferença.
2. Implementar `initialize` e `jacobi_iteration` (as funções pedidas pelo enunciado) e as funções da seção 4: `jacobi_cpu`, `gauss_seidel_cpu` e `compare`.
3. No `main`, ler `n iter [--gs]`, rodar Jacobi (ou Gauss-Seidel com `--gs`) e gravar o `room.txt` no formato que o `show_room.py` espera.
4. Gerar o mapa com n = 100 e 1.000 iterações e comparar com a figura do enunciado.
5. Enviar para a Pessoa 2 as quatro funções prontas para copiar.

### Critérios de aceite

- [ ] Compila sem warnings com `gcc -O2 -Wall -Wextra`.
- [ ] Com n = 12, interior a 0 °C, o ponto `(10, 6)` vale **25** após 1 iteração e **37,5** após 2 iterações. O ponto `(9, 6)` vale **6,25** após 2.
- [ ] Com n = 100 e 1.000 iterações, o mínimo da malha fica perto de **3,0** e o mapa é parecido com a figura do enunciado.
- [ ] O Gauss-Seidel converge mais rápido: com o mesmo número de iterações, o centro da sala fica mais quente que no Jacobi.
- [ ] `compare` devolve 0 e aponta a posição certa quando um único ponto é alterado de propósito.

### Para o relatório (Tarefa 1)

- como foram a inicialização e o mapeamento da lareira para índices;
- a captura do mapa de calor;
- o teste à mão;
- a diferença entre Jacobi e Gauss-Seidel.

---

## 6. Pessoa 2 — CUDA e medição de tempo (Tarefa 2)

**Arquivos:** `heat_cuda.cu` e `Makefile`. **Precisa de GPU:** sim.

### Tarefas

1. Criar o `heat_cuda.cu` a partir do `heat.c`. Até a Pessoa 1 entregar, usar *stubs* simples com as assinaturas da seção 4.
2. Implementar o `jacobi_kernel` com um grid-stride loop 2D:

   ```c
   for (int i = blockIdx.y * blockDim.y + threadIdx.y + 1; i < n - 1; i += blockDim.y * gridDim.y)
     for (int j = blockIdx.x * blockDim.x + threadIdx.x + 1; j < n - 1; j += blockDim.x * gridDim.x)
       g[IDX(i, j)] = 0.25 * (...);
   ```

3. No host:
   - tratar os argumentos (seção 3);
   - alocar e inicializar as duas matrizes, copiar para a GPU e rodar `iter` kernels com a troca de ponteiros;
   - copiar o resultado de volta;
   - medir cada trecho com eventos CUDA (seção 3).
4. Sem `--no-cpu`: rodar `jacobi_cpu` e `gauss_seidel_cpu` (cada um sobre uma cópia recém-inicializada) e medir os dois. Validar a GPU contra o Jacobi da CPU com `compare`.
5. Imprimir a linha CSV (seção 3). Com `--room`, gravar o `room.txt` a partir do resultado da GPU.
6. Escrever o `Makefile`:
   - `make` gera `heat`, `heat_cuda` e `heat_body`;
   - `make clean` apaga os binários;
   - flags `-O2`, e `-arch` adequado à GPU da máquina dos experimentos.

### Critérios de aceite

- [ ] `ok = 1` para n = 12 com iter = 1 e 2, e o `room.txt` da GPU tem os mesmos valores do teste à mão da Pessoa 1.
- [ ] `ok = 1` quando `n` não é múltiplo de `t` (ex.: `n = 1000, t = 16`).
- [ ] `ok = 1` quando `b × t < n` (ex.: `n = 1024, t = 8, b = 2`).
- [ ] `ok = 1` em `n = 2048, iter = 1000, t = 32, b = 0`.
- [ ] O `stdout` tem exatamente uma linha CSV no formato da seção 3. Com `--no-cpu`, as colunas certas ficam vazias.
- [ ] Nenhum erro CUDA ignorado: todas as chamadas passam por `CUDA_CHECK`.

### Para o relatório (Tarefa 2)

- a organização do kernel e das duas matrizes;
- o grid-stride loop e a cobertura da malha;
- como os tempos são medidos;
- a validação contra a CPU.

---

## 7. Pessoa 3 — Corpo quente e experimentos (Tarefa 3)

**Arquivos:** `heat_body.cu`, `experimentos.sh` e `analise.py`. **Precisa de GPU:** sim.

### Tarefas

1. **Enquanto a Tarefa 2 não fica pronta:**
   - escrever e testar `is_body` (seção 3);
   - escrever o `experimentos.sh` e o `analise.py`, usando linhas CSV de exemplo no formato da seção 3.
2. Criar o `heat_body.cu` como cópia do `heat_cuda.cu` final:
   - `initialize` coloca 37 °C nas células do corpo;
   - o kernel, `jacobi_cpu` e `gauss_seidel_cpu` **pulam** as células do corpo, sem calcular e depois sobrescrever;
   - a coluna `versao` sai como `comcorpo`.
3. `experimentos.sh`:
   - roda `make`;
   - para cada programa e configuração da seção 3, faz 1 execução sem flags e 2 com `--no-cpu`;
   - acrescenta tudo em `resultados/resultados.csv`, escrevendo o cabeçalho uma vez;
   - grava a saída do `nvidia-smi` e do `lscpu` em `resultados/maquina.txt`.
4. `analise.py`:
   - calcula as medianas por configuração e verifica se todas as linhas com `ok` preenchido têm `ok = 1`;
   - calcula os speedups e gera as tabelas, em Markdown ou LaTeX, e os gráficos.
   - **Aceleração com CUDA:** `cpu_gs_ms / kernel_ms` e `cpu_gs_ms / (h2d_ms + kernel_ms + d2h_ms)`, e as mesmas razões com o `cpu_jacobi_ms`.
   - **Efeito do corpo:** `kernel_ms(semcorpo) / kernel_ms(comcorpo)` com os mesmos parâmetros, e o mesmo para o tempo total. Um valor acima de 1 significa que a versão com corpo foi mais rápida.
5. Gerar os mapas de calor com e sem corpo (`--room`, n = 100, iter = 1.000) usando o `show_room.py`.

### Critérios de aceite

- [ ] Depois de rodar, **todas** as células do corpo valem exatamente 37,0, nos resultados da CPU e da GPU.
- [ ] `ok = 1` em todas as configurações do `heat_body`, incluindo `n` não múltiplo de `t` e `b × t < n`.
- [ ] O `experimentos.sh` roda do zero com um único comando e gera `resultados/resultados.csv` com 66 linhas de dados (11 configurações × 3 execuções × 2 programas).
- [ ] O `analise.py` roda sobre esse CSV e gera as tabelas e gráficos sem edição manual.
- [ ] O mapa de calor com corpo mostra o quadrado a 37 °C no centro.

### Para o relatório (Tarefa 3 e experimentos)

- a escolha da posição e do tamanho do corpo;
- os mapas de calor;
- as tabelas e gráficos;
- a análise do efeito do corpo: a divergência de warps causada pelo `if`, contra o número menor de células calculadas.

---

## 8. Primeiro teste em conjunto

Assim que a Pessoa 1 e a Pessoa 2 tiverem uma versão rodando:

1. Rodar n = 12 com 1 iteração e conferir o ponto `(10, 6)`, logo abaixo do meio da lareira: deve dar **25**.
   - Se der outro valor, algo está atualizando a matriz no lugar.
2. Repetir com 2 iterações: `(10, 6)` deve dar **37,5** e `(9, 6)` deve dar **6,25**.
   - Se `(10, 6)` repetir 25, a troca das matrizes não está acontecendo.
3. Rodar com `n = 1000, t = 16` (não múltiplo) e com `b` pequeno (`b × t < n`): os dois devem dar `ok = 1`.

---

## 9. Relatório e entrega

- O **PDF** é organizado por **Tarefa 1, 2 e 3**, com os subitens do enunciado bem identificados, porque cada um é pontuado separadamente.
  - Cada pessoa escreve a sua tarefa: como implementou, as dificuldades que encontrou, como verificou o resultado e as capturas de tela.
  - A análise traz as duas comparações da Pessoa 3: a aceleração com CUDA (deixando claro se inclui as transferências) e o efeito do corpo quente (com a explicação).
- **Fechamento:**
  - a Pessoa 3 organiza tabelas, figuras e conclusões;
  - a Pessoa 2 confere os tempos usados nos cálculos;
  - a Pessoa 1 revisa as evidências de corretude e monta o **PDF** e o **ZIP**, com `heat.c`, `heat_cuda.cu`, `heat_body.cu`, `Makefile`, `experimentos.sh`, `analise.py` e `show_room.py`.
