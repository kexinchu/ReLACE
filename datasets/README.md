# Data, models, and initial indexes

The artifact currently supplies the exact three LightGBM text models and local
input identities, plus explicit preparation utilities. Original large vector
files and initial indexes are not hosted here. Some historical splits and index
construction settings remain unresolved; the commands below do not silently
substitute a different corpus or graph for those used in the paper.

## Restore the models

From the repository root:

```bash
python3 scripts/restore_models.py
```

The archives under `artifact/models/` restore these exact inputs used by the
checked-in runners:

- `Models/model_path/t2i-10M-v4/model_gbdt_2000.txt`
- `Models/model_path/laion-10M/model_gbdt_2000.txt`
- `Models/model_path/webvid-8M/model_gbdt_2000.txt`

The T2I XZ archive is split into ordered parts to keep individual Git files
small. The restoration tool checks the combined compressed SHA-256, raw size,
and raw SHA-256, and refuses to overwrite a different local model. The manifest
records both hashes and sizes. These are historical runtime models; their
presence does not establish the training provenance of every model table in the
latest paper. Restoring them requires only Python's standard library.

## Input identities and formats

`inputs.json` records the actual local file sizes, binary headers, and sampled
fingerprints. Validate a separately obtained copy with:

```bash
python3 datasets/verify_inputs.py --root .
```

A sampled fingerprint covers the decimal byte size, first 1 MiB, and last 1 MiB;
it is explicitly not a full-file checksum. Missing/mismatching inputs cause a
nonzero exit status. The manifest includes auxiliary and historical inputs as
well as the files used by current runners.

| Dataset | Actual local base rows | Dimensions | Runtime metric | Additional rows |
| --- | ---: | ---: | --- | ---: |
| T2I-10M | 10,000,000 | 200 | inner product | 10,000,000 |
| LAION-10M | 10,004,480 | 512 | squared L2 | 10,004,480 |
| WebVid-8M | 8,000,000 | 512 | inner product | 2,721,215 |

Fbin vectors use two little-endian uint32 values `(rows, dimensions)` followed
by row-major float32 data. IDs are zero-based. Some GT files contain only a
header and uint32 IDs; others append a distance matrix. Check the manifest and
loader rather than treating every `.bin` as the same layout. The new `gt`
command emits IDs only. Cosine and inner product are interchangeable only after
consistent normalization; the utilities never normalize implicitly.

## Public sources and unresolved provenance

- T2I: the existing `relance/prepare_data.sh` names the Yandex
  `https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/` source
  (`base.10M.fbin`, `query.learn.50M.fbin`, `query.public.100K.fbin`). Additional
  base slicing is documented in `baselines/roargraph/files/DOWNLOAD_ADDITIONAL_10M.md`.
  Compare recovered files to `inputs.json`; a matching filename is not evidence
  of matching vectors. The historical T2I GT corpus/ordering still needs confirmation.
- LAION: historical preparation code concatenates image/text shards
  `0,1,2,3,4,5,6,7,9,10`; additional images are shards `11` through `20`.
  The legacy downloader refers to LAION400M embedding endpoints, whereas the
  latest manuscript describes a LAION-5B subset. That discrepancy is unresolved.
  Do not present a newly selected LAION-5B subset as the measured data.
- WebVid: the historical preprocessing source is
  [CLIP-WebVid](https://huggingface.co/datasets/iejMac/CLIP-WebVid).
  It normalizes each frame, averages frames, then normalizes the video mean.
  The local historical preparation script targets a 10M split, not the measured
  8M base. The exact selected video IDs, skipped shards, and 8M/2,721,215 split
  are not established. An upstream URL alone cannot regenerate the exact index.
- The [RoarGraph Zenodo record](https://zenodo.org/records/11090378) provides
  WebVid-2.5M vectors and several 10K query/GT files. It does **not** provide the
  ReLACE WebVid-8M corpus and is not a drop-in replacement.

## Preparation utilities

Install `numpy`; install `faiss-cpu` only when generating exhaustive GT.
All outputs must be new paths. These are explicit transformations, not claims
that an unresolved split has been recovered.

```bash
# Extract rows from an existing float32 fbin; writes a corrected header.
python3 datasets/prepare.py slice \
  --input data/Text2Image10M/query.train.10M.fbin \
  --start 1000000 --count 1000000 --output /tmp/train_1M.fbin

# Concatenate NPY matrices in the explicitly provided order, without normalization.
python3 datasets/prepare.py concat-npy \
  --inputs /path/to/img_emb_0.npy /path/to/img_emb_1.npy \
  --output /tmp/base_subset.fbin

# Exact IP top-100 against base followed by inserted vectors, preserving ID order.
python3 datasets/prepare.py gt \
  --base data/Text2Image10M/base.10M.fbin experiments/t2i10m_query_sets/data/insert_2M.fbin \
  --queries experiments/t2i10m_query_sets/data/train_1M.fbin \
  --metric ip --k 100 --threads 32 --output /tmp/train_1M.gt.bin
```

The GT command builds a Faiss Flat index in RAM and is computationally expensive
at paper scale. For L2 use `--metric l2`. The 12M T2I experiment's exact known
split is implemented in `experiments/t2i10m_query_sets/prepare_data.py`: inserted
vectors are additional rows `[0:2M]`, test queries `[0:1M]`, and historical
queries `[1M:2M]`. Its pipeline also generates exhaustive GT and query cohorts.
Run it only after obtaining and verifying the underlying input files.

For dynamic checkpoint recall, GT must use the exact live corpus at the
checkpoint, including insertions and deletions, with an explicit live-ID mapping.
Static base-plus-additional GT is not a substitute for checkpoint recall.

## Initial indexes

The two graph implementations must use the same actual initial graph within a
comparison. Current revision `run_exp2.py` names `partial_rebuild.index` (T2I),
`partial_build.index` (LAION), and `webvid8M_HNSWBottom_M16_efC500_MEX48.index`
(WebVid). The old fairness runner instead uses `webvid8M_HNSW_NGFix.index`.
Do not rename one to the other to satisfy a missing-file check.

For a **new**, clearly labeled bottom-layer HNSW graph, the existing constructor
can be invoked as follows (the historical microbenchmark uses M=16, efC=500):

```bash
cmake --build NGFix/build --target build_hnsw_bottom build_hnsw_ngfix --parallel 4
./NGFix/build/test/build_hnsw_bottom \
  --base_data_path data/Text2Image10M/base.10M.fbin --metric ip_float \
  --M 16 --MEX 48 --efC 500 --result_hnsw_index_path /tmp/t2i-new-base.index
./NGFix/build/test/build_hnsw_ngfix \
  --base_graph_path /tmp/t2i-new-base.index --metric ip_float \
  --train_query_path /path/to/training_queries.fbin \
  --train_gt_path /path/to/matching_gt.bin --result_index_path /tmp/t2i-new-repaired.index
```

These commands demonstrate supported construction and repair APIs, but do not
recreate the historical `partial_*` indexes. The latest manuscript describes
construction degree 32 and efConstruction=2000, so the recorded M16/efC500
microbenchmark settings cannot be assigned to that experiment without evidence.
Exact index acquisition or complete construction histories remain required.

## Training versus restoring

`Models/scripts/train_and_test_minidata.py` trains several model families from
feature records; it imports pandas, scikit-learn, LightGBM and Torch-backed
model modules. `Models/scripts/load_bin_data.py` defines its input record format.
The old `collect_training_data_multi_ef.py` is a placeholder, not a working
feature-generation pipeline. Use the supplied pretrained models for the
published runtime inputs; do not claim a default training run reproduces their
weights. Exact feature collection/training configurations remain to be recovered.
