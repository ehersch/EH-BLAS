"""Run old and current matmul sequentially with identical inputs and build flags.
Usage: python3 benchmarks/compare_storage.py
"""
import csv
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ['-std=c++17', '-O3', '-march=native', '-fopenmp']
HARNESS = r'''
#include "matrix.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
#include <omp.h>
double element(const Matrix& a, size_t i, size_t j) {
#ifdef OLD_STORAGE
 return a.M[i][j];
#else
 return a.at(i,j);
#endif
}
int main() {
 std::cout << "variant,size,sample,ms,checksum\n" << std::setprecision(17);
 for (int n : {256,512,1024}) {
  std::mt19937 gen(42);
  std::uniform_real_distribution<double> dist(-1,1);
  std::vector<std::vector<double>> a(n,std::vector<double>(n)), b=a;
  for(auto& row:a) for(auto& x:row) x=dist(gen);
  for(auto& row:b) for(auto& x:row) x=dist(gen);
  Matrix A(a),B(b);
  auto reference=Matrix::matmul(A,B);
  for(int variant=0;variant<3;++variant) {
   auto multiply=[&]() { return variant==0 ? Matrix::matmul(A,B) : variant==1 ? Matrix::matmul_parallel(A,B) : Matrix::matmul_blocked(A,B); };
   auto warmup=multiply();
   for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
    double expected=element(*reference,i,j), actual=element(*warmup,i,j);
    if(!std::isfinite(actual) || std::abs(actual-expected)>1e-8+1e-5*std::abs(expected)) throw std::runtime_error("correctness failure");
   }
   for(int sample=0;sample<3;++sample) {
    auto start=std::chrono::steady_clock::now();
    auto C=multiply();
    auto end=std::chrono::steady_clock::now();
    double checksum=0;
    for(int i=0;i<n;++i) for(int j=0;j<n;++j) checksum+=element(*C,i,j);
    std::cout << (variant==0?"naive":variant==1?"parallel":"blocked") << ',' << n << ',' << sample << ',' << std::chrono::duration<double,std::milli>(end-start).count() << ',' << checksum << std::endl;
   }
  }
 }
}
'''

def run(args, **kwargs):
    return subprocess.check_output(args, cwd=ROOT, text=True, **kwargs)

records=[]
with tempfile.TemporaryDirectory(prefix='ehblas-storage-') as tmp:
    binaries={}
    for layout in ['nested','flat']:
        folder=Path(tmp)/layout
        folder.mkdir()
        for name in ['matrix.cpp','matrix.h']:
            source=run(['git','show',f'e54b8ce:src/{name}']) if layout=='nested' else (ROOT/'src'/name).read_text()
            (folder/name).write_text(source)
        (folder/'bench.cpp').write_text(HARNESS)
        binary=folder/'bench'
        run(['g++-14',*FLAGS,*(['-DOLD_STORAGE'] if layout=='nested' else []),str(folder/'bench.cpp'),str(folder/'matrix.cpp'),'-o',str(binary)])
        binaries[layout]=binary
    env={**os.environ,'OMP_NUM_THREADS':'8','OMP_DYNAMIC':'FALSE'}
    for round_id in range(3):
        for layout in (['nested','flat'] if round_id%2==0 else ['flat','nested']):
            print(f'Round {round_id+1}/3: {layout}',flush=True)
            output=run([str(binaries[layout])],env=env)
            for row in csv.DictReader(io.StringIO(output)):
                records.append(dict(layout=layout,round=round_id+1,variant=row['variant'],size=int(row['size']),sample=int(row['sample']),ms=float(row['ms']),checksum=float(row['checksum'])))
metadata=dict(flags=FLAGS,threads=8,rounds=3,samples_per_round=3,old_commit=run(['git','rev-parse','e54b8ce']).strip(),current_commit=run(['git','rev-parse','HEAD']).strip(),compiler=run(['g++-14','--version']).splitlines()[0])
(ROOT/'benchmarks/storage_results.json').write_text(json.dumps(dict(metadata=metadata,records=records),indent=2)+'\n')
for n in [256,512,1024]:
    for variant in ['naive','parallel','blocked']:
        groups=[[r['ms'] for r in records if r['layout']==layout and r['size']==n and r['variant']==variant] for layout in ['nested','flat']]
        old,new=map(statistics.median,groups)
        checks=[r['checksum'] for r in records if r['size']==n and r['variant']==variant]
        assert max(checks)-min(checks)<1e-7*max(1,max(map(abs,checks))), 'cross-layout checksum mismatch'
        print(f'{n} {variant:8} nested median={old:.3f} flat median={new:.3f} speedup={old/new:.2f}x; averages={statistics.mean(groups[0]):.3f}/{statistics.mean(groups[1]):.3f}')
