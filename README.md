# EP2 — MAC0219: Equação de calor com CUDA

## Como editar o relatório

O relatório fica em `relatorio/`. O `main.tex` só junta as partes; o texto vai nos arquivos de `relatorio/Secoes/`:

| Arquivo | Conteúdo |
|---|---|
| `introducao.tex` | objetivos e máquina dos experimentos |
| `tarefa1.tex` | Tarefa 1 (Pessoa 1) |
| `tarefa2.tex` | Tarefa 2 (Pessoa 2) |
| `tarefa3.tex` | Tarefa 3 (Pessoa 3) |
| `Resultados.tex` | experimentos, speedups e efeito do corpo |
| `conclusao.tex` | conclusão |

- Cada um escreve na seção da sua tarefa, substituindo os comentários `% TODO`.
- Imagens vão em `relatorio/Secoes/images/` e os gráficos da análise em `relatorio/Secoes/images/analise/`. No `\includegraphics`, o caminho começa em `Secoes/images/...`.
- Os comentários dos arquivos já trazem modelos de figura, subfigura e tabela para copiar.
- A capa (nomes e NUSP) fica em `relatorio/Capa/capa.tex`.

Para compilar:

```bash
cd relatorio
latexmk -pdf main.tex
```

O PDF sai em `relatorio/main.pdf` (não vai para o git). Também dá para subir a pasta `relatorio/` no Overleaf e usar `main.tex` como documento principal.

Dividimos o EP em três frentes, mais ou menos uma por tarefa. A Pessoa 1 faz o sequencial e a validação, a Pessoa 2 implementa a versão CUDA, e a Pessoa 3 acrescenta o corpo quente e roda os experimentos.

Este arquivo é o resumo para a gente. Quem for usar um agente de código cola o `plano_EP2.md` (a versão detalhada, com contratos e critérios de aceite) e diz qual pessoa é.

## Quem faz o quê

| Pessoa | Tarefa | Arquivos | Precisa de GPU? |
|---|---|---|---|
| 1 | T1: sequencial e validação | `heat.c` | Não, é C puro |
| 2 | T2: CUDA e medição de tempo | `heat_cuda.cu`, `Makefile` | Sim |
| 3 | T3: corpo quente e experimentos | `heat_body.cu`, `experimentos.sh`, `analise.py` | Sim |

Cada um mexe só nos próprios arquivos. Se precisar de algo de outra pessoa que ainda não está pronto, usa uma versão provisória com a mesma assinatura e avisa no grupo.

## O que já combinamos

- **Malha:** seguimos o `heat.c` fornecido. Se ele deixar livre, a malha tem n × n pontos contando as bordas, num vetor 1D. A linha n−1 é a parede da lareira, exibida no topo por show_room.py.
- **Temperaturas:** paredes a 20 °C, lareira a 100 °C (de 3 m a 7 m na parede de cima) e **interior começando a 0 °C**. Com 0 °C o resultado bate com a figura do enunciado, em que o centro da sala fica mais frio que as paredes.
- **Tipo numérico:** o mesmo do `heat.c`. Se for livre, `double`.
- **Linha de comando:** `./heat_cuda n iter t b`. O bloco tem `t × t` threads e a grade tem `b × b` blocos. Com `b = 0`, o programa calcula a grade sozinho.
  - `--no-cpu` pula a CPU, para as repetições dos experimentos.
  - `--room` grava o mapa a partir do resultado da GPU.
- **Saída:** cada execução imprime uma linha CSV com os parâmetros, os tempos (CPU, cópia para a GPU, kernel, cópia de volta) e o resultado da validação. Assim o script só junta as linhas num arquivo.
- **Corpo quente:** um quadrado de 4 m a 6 m no centro da sala, a 37 °C. As células do corpo não são calculadas.
- **Speedup:** usamos como referência um **Gauss-Seidel** na CPU, porque o enunciado pede isso. Para conferir se a GPU está certa, comparamos com o Jacobi na CPU.
- **Máquina dos experimentos:** vegeta (Ryzen 7 5700G e GeForce RTX 3060).

## Pessoa 1 — Sequencial e validação

- Completar `initialize` e `jacobi_iteration` no `heat.c`, gerar o `room.txt` e conferir o mapa com `show_room.py` (n = 100, 1.000 iterações).
- Fazer também o Gauss-Seidel na CPU.
- Escrever o verificador que compara CPU e GPU célula a célula e diz o maior erro e onde ele ocorreu.
- Passar as funções de CPU e o verificador para a Pessoa 2.

**Está pronto quando:**
- o teste à mão bate (ver abaixo);
- o mapa fica parecido com a figura do enunciado, com o mínimo perto de 3 °C.

## Pessoa 2 — CUDA e medição de tempo

- Fazer o Jacobi na GPU com duas matrizes, trocando os ponteiros a cada iteração.
- Usar blocos e grade 2D com um *grid-stride loop*, para cobrir a malha com qualquer `b`.
- Medir os tempos com eventos CUDA, depois de um aquecimento.
- Imprimir a linha CSV e escrever o `Makefile`.

**Está pronto quando:**
- o teste à mão bate na GPU;
- a validação passa com `n` não múltiplo de `t`;
- a validação passa com `b` pequeno demais para a malha;
- a validação passa numa malha grande (n = 2048).

## Pessoa 3 — Corpo quente e experimentos

- Enquanto a Tarefa 2 não fica pronta, já dá para escrever o `is_body`, o script dos experimentos e a análise, usando linhas CSV de exemplo.
- Depois, copiar o `heat_cuda.cu` para `heat_body.cu` e acrescentar o corpo.
- **Experimentos:**
  - iterações fixas em 1.000;
  - n ∈ {512, 1024, 2048} × t ∈ {8, 16, 32}, mais 2 configurações com `b` pequeno: 11 no total;
  - 3 repetições de cada, usando a mediana;
  - tudo isso para as versões com e sem corpo.
- Gerar os mapas de calor, as tabelas e os gráficos.

**Está pronto quando:**
- o corpo fica a 37 °C em todas as células;
- a validação passa em todas as configurações;
- o script roda tudo com um comando, e a análise gera as tabelas sem edição manual.

## Ordem sugerida

1. **Hoje:** cada um lê o `heat.c` e o `show_room.py` fornecidos. Se algo contradisser as decisões acima, a gente ajusta junto antes de começar.
2. **Em paralelo:** a Pessoa 1 faz o sequencial, a Pessoa 2 começa o kernel com uma versão provisória das funções de CPU, e a Pessoa 3 prepara o `is_body` e os scripts.
3. **Primeiro encontro:** o teste à mão, com a CPU e a GPU rodando.
4. **Depois:** a Pessoa 2 fecha a Tarefa 2 e a Pessoa 3 cria a Tarefa 3 e roda os experimentos.
5. **Por último:** o relatório e a entrega.

## Primeiro teste em conjunto

Malha n = 12, olhando a célula logo abaixo do meio da lareira, com o interior a 0 °C:

| Célula | Após 1 iteração | Após 2 iterações |
|---|---|---|
| Logo abaixo da lareira | (100 + 0 + 0 + 0) / 4 = **25** | (100 + 0 + 25 + 25) / 4 = **37,5** |
| Duas abaixo da lareira | 0 | 25 / 4 = **6,25** |

- Se a primeira iteração não der 25, alguém está atualizando a matriz no lugar.
- Se a segunda repetir 25, a troca das matrizes não está acontecendo.

Depois testamos com `n` não múltiplo de `t` e com `b` pequeno.

## Relatório e entrega

- **PDF:** organizado por **Tarefa 1, 2 e 3**, porque cada subtarefa é pontuada separadamente.
  - Cada um escreve a sua: como implementou, as dificuldades, como verificou e as capturas de tela.
  - **Aceleração com CUDA:** tempo da CPU (Gauss-Seidel e Jacobi) dividido pelo tempo da GPU. Mostramos o speedup só com o kernel e também com as transferências.
  - **Efeito do corpo quente:** tempo da GPU sem corpo dividido pelo tempo da GPU com corpo, nas mesmas etapas. Um valor acima de 1 indica que a versão com corpo foi mais rápida. Explicamos o porquê: a divergência entre as threads, contra o número menor de células calculadas.
- **Fechamento:**
  - a Pessoa 3 organiza as tabelas, figuras e conclusões;
  - a Pessoa 2 confere os tempos;
  - a Pessoa 1 revisa as evidências de corretude e monta o PDF e o ZIP com os fontes, o `Makefile` e os scripts.

## Execução das Tarefas 1 e 2

Usamos índices a partir de zero, n ≥ 2, iter ≥ 0, double e linha n−1 no topo. Em C, a matriz é contígua com uma tabela de ponteiros para manter as assinaturas do esqueleto. No CUDA, o índice é i*n+j. Cada executável é independente. O mapa usa seis casas decimais. A validação interna compara os doubles antes da gravação, com tolerância absoluta de 1e-9.

Na máquina NVIDIA, execute `bash verificar_t1_t2.sh`. O script compila somente estas duas tarefas, compara os mapas dos dois executáveis, testa os casos de aceite e mede as 11 configurações sem corpo com três repetições. Grava o ambiente, o commit, a validação e o CSV em um ZIP identificado no terminal. Para escolher a arquitetura explicitamente, use, por exemplo, `CUDA_ARCH=sm_75 bash verificar_t1_t2.sh` em uma GPU de capacidade 7.5. O padrão do Makefile é native.

Na vegeta (RTX 3060), a rodada foi executada com os comandos abaixo. O script fixa a localidade C para o awk interpretar os decimais do room.txt. Os dados da versão sem corpo estão em `dados/vegeta/t1_t2/`.

```bash
export PATH="/usr/local/cuda-13.0/bin:$PATH"
NVCC=/usr/local/cuda-13.0/bin/nvcc CUDA_ARCH=sm_86 bash verificar_t1_t2.sh
```

## Execução da Tarefa 3

O `heat_body.cu` é uma cópia do `heat_cuda.cu` com um corpo a 37 °C entre 4 m e 6 m em x e em y. A função `is_body` decide quais células são do corpo usando só inteiros, e é a mesma no host e no kernel. O `initialize` grava 37 °C nessas células, e o Jacobi, o Gauss-Seidel e o kernel as pulam. O programa sai com erro se alguma célula do corpo deixar de valer exatamente 37 °C, na CPU ou na GPU. A coluna `versao` sai como `comcorpo`.

Na máquina NVIDIA, execute `bash experimentos.sh`. O script compila `heat_cuda` e `heat_body`, valida o corpo, grava os mapas com n = 100 e mil iterações e mede as 11 configurações nos dois programas, com três repetições cada (66 linhas). Grava tudo em um ZIP identificado no terminal. Na vegeta, use os mesmos comandos das Tarefas 1 e 2:

```bash
export PATH="/usr/local/cuda-13.0/bin:$PATH"
NVCC=/usr/local/cuda-13.0/bin/nvcc CUDA_ARCH=sm_86 bash experimentos.sh
```

Descompacte o ZIP em `dados/vegeta/t3/` e rode `python3 analise.py`. O script confere a validação, calcula as medianas e os speedups, grava as tabelas em `relatorio/Secoes/tabelas_t3.tex` e as figuras em `relatorio/Secoes/images/`. Os mapas de calor são gerados pelo `show_room.py` fornecido, sem alterá-lo.
