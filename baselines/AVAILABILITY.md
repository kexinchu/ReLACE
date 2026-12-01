# Baseline availability

| Method | Available integration | Pinned measured version | Remaining dependency |
| --- | --- | --- | --- |
| NGFix | In-tree source and periodic-repair runner | Repository commit | Exact data/index and per-figure protocol |
| HNSW / FAISS-IVF | `faiss_runtime_test/` | Original Faiss package version not recorded here | Restore vectors/GT; recover measured environment and command |
| OOD-DiskANN | `diskann/` patches, added harness, build/run instructions | `77a36ae1eebe7fe60eca82466cb9d30e9a1b319b` of matchyc/DiskANN | Exact inputs, OOD augmentation and periodic-rebuild configuration |
| RoarGraph | `roargraph/` patches and added harness | `7c9ef95dcb9b1022a2e3b8dfee55409ad73c605e` of matchyc/RoarGraph | Exact projection-index construction and input files |
| Quake | Historical result CSVs | Not recovered | Measured checkout, local changes, workload adapter and run commands |
| FreshDiskANN | Latest manuscript table values | Not recovered | Implementation/version, workload adapter and original measurements |
| SPFresh | Latest manuscript table values | Not recovered | Implementation/version, workload adapter and original measurements |

Use [DiskANN instructions](diskann/README.md) and
[RoarGraph instructions](roargraph/README.md) for the recorded integrations.
Those instructions describe reconstruction from pinned upstream code; successful
patch/build verification must be distinguished from paper-scale experiment runs.

Upstream starting points, **not substitutions for missing measured versions**:

- [Faiss](https://github.com/facebookresearch/faiss)
- [Quake](https://github.com/marius-team/quake)
- [SPFresh](https://github.com/SPFresh/SPFresh) and [SPTAG](https://github.com/microsoft/SPTAG)
- [FreshDiskANN paper](https://arxiv.org/abs/2105.09613)

A current upstream checkout plus default settings is not sufficient to claim
reproduction of the paper's baseline rows. Do not identify the OOD-DiskANN
harness as the FreshDiskANN experiment solely because both descend from DiskANN.
