#!/bin/bash

python3 /workspace/RoarGraph/faiss_runtime_test/runtime_test.py \
  --base_data_path        /workspace/OOD-ANNS/data/Text2Image10M/base.10M.fbin \
  --additional_vector_path /workspace/OOD-ANNS/data/Text2Image10M/base.additional.10M.fbin \
  --query_path            /workspace/OOD-ANNS/data/comparison_10M/query.test.8M.fbin \
  --gt_path               /workspace/OOD-ANNS/data/comparison_10M/test.gt.8M.bin \
  --metric                ip \
  --hnsw_m                32 \
  --hnsw_efc              500 \
  --ef_search             1000 \
  --K                     100 \
  --duration_minutes      300 \
  --warmup_seconds        60 \
  --result_dir            /workspace/OOD-ANNS/Results/Text2Image-10M-FAISS \
  --result_file           runtime_faiss_300min.csv


  python3 /workspace/RoarGraph/faiss_runtime_test/runtime_test_ivf.py \
  --base_data_path         /workspace/OOD-ANNS/data/Text2Image10M/base.10M.fbin \
  --additional_vector_path /workspace/OOD-ANNS/data/Text2Image10M/base.additional.10M.fbin \
  --query_path             /workspace/OOD-ANNS/data/comparison_10M/query.test.8M.fbin \
  --gt_path                /workspace/OOD-ANNS/data/comparison_10M/test.gt.8M.bin \
  --metric                 ip \
  --nlist                  4096 \
  --nprobe                 128 \
  --K                      100 \
  --duration_minutes       300 \
  --warmup_seconds         60 \
  --result_dir             /workspace/OOD-ANNS/Results/Text2Image-10M-FAISS-IVF \
  --result_file            runtime_faiss_ivf_300min.csv