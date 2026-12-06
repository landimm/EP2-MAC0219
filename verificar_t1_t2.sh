#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")"
root=$PWD
out=$(mktemp -d "${TMPDIR:-/tmp}/ep2-t1-t2.XXXXXX")
make -B heat heat_cuda
cd "$out"
{ git -C "$root" rev-parse HEAD; uname -sr; lscpu; nvidia-smi; nvcc --version; gcc --version; } > maquina.txt
for k in 0 1 2 1000; do
    n=12
    if [[ $k == 1000 ]]; then n=100; fi
    "$root/heat" "$n" "$k"
    mv room.txt cpu.txt
    "$root/heat_cuda" "$n" "$k" 8 0 --room >> validacao.csv
    cmp cpu.txt room.txt
    if [[ $k == 1 ]]; then awk 'NR==11 {exit !($7==25)}' room.txt; fi
    if [[ $k == 2 ]]; then awk 'NR==10 && $7!=6.25 {exit 1} NR==11 && $7!=37.5 {exit 1}' room.txt; fi
done
"$root/heat_cuda" 1000 10 16 0 >> validacao.csv
"$root/heat_cuda" 1024 10 8 2 >> validacao.csv
echo 'versao,n,iter,t,b,cpu_jacobi_ms,cpu_gs_ms,h2d_ms,kernel_ms,d2h_ms,max_err,max_i,max_j,ok' > semcorpo.csv
sample() {
    echo "n=$1 t=$2 b=$3"
    "$root/heat_cuda" "$1" 1000 "$2" "$3" >> semcorpo.csv
    for rep in 2 3; do "$root/heat_cuda" "$1" 1000 "$2" "$3" --no-cpu >> semcorpo.csv; done
}
for n in 512 1024 2048; do for t in 8 16 32; do sample "$n" "$t" 0; done; done
sample 1024 16 8
sample 2048 32 4
awk -F, 'NF!=14 {exit 1} NR>1 && (NR-2)%3==0 && $14!="1" {exit 1}
NR>1 && (NR-2)%3!=0 && ($6 $7 $11 $12 $13 $14)!="" {exit 1}
END {if(NR!=34) exit 1}' semcorpo.csv
zip -q resultados_t1_t2.zip maquina.txt validacao.csv semcorpo.csv
echo "Envie este arquivo: $out/resultados_t1_t2.zip"
