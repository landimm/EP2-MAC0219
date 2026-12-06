#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")"
root=$PWD
out=$(mktemp -d "${TMPDIR:-/tmp}/ep2-t3.XXXXXX")
make -B heat_cuda heat_body
cd "$out"
{ git -C "$root" rev-parse HEAD; uname -sr; lscpu; nvidia-smi; nvcc --version; gcc --version; } > maquina.txt
for k in 0 1 2; do "$root/heat_body" 12 "$k" 8 0 >> validacao.csv; done
"$root/heat_body" 1000 10 16 0 >> validacao.csv
"$root/heat_body" 1024 10 8 2 >> validacao.csv
for p in heat_cuda heat_body; do
    "$root/$p" 100 1000 8 0 --room >> validacao.csv
    mv room.txt "room_$p.txt"
done
awk 'NR>=41 && NR<=60 {for (j=41; j<=60; j++) if ($j!=37) exit 1}' room_heat_body.txt
echo 'versao,n,iter,t,b,cpu_jacobi_ms,cpu_gs_ms,h2d_ms,kernel_ms,d2h_ms,max_err,max_i,max_j,ok' > resultados.csv
sample() {
    for p in heat_cuda heat_body; do
        echo "$p n=$1 t=$2 b=$3"
        "$root/$p" "$1" 1000 "$2" "$3" >> resultados.csv
        for rep in 2 3; do "$root/$p" "$1" 1000 "$2" "$3" --no-cpu >> resultados.csv; done
    done
}
for n in 512 1024 2048; do for t in 8 16 32; do sample "$n" "$t" 0; done; done
sample 1024 16 8
sample 2048 32 4
awk -F, 'NF!=14 {exit 1} NR>1 && (NR-2)%3==0 && $14!="1" {exit 1}
NR>1 && (NR-2)%3!=0 && ($6 $7 $11 $12 $13 $14)!="" {exit 1}
END {if(NR!=67) exit 1}' resultados.csv
zip -q resultados_t3.zip maquina.txt validacao.csv resultados.csv room_heat_cuda.txt room_heat_body.txt
echo "Envie este arquivo: $out/resultados_t3.zip"
