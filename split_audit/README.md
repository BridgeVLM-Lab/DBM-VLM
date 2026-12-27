# BridgeDBM Split Audit Files

- `cluster_split_manifest.csv`: Scene-cluster 80/10/10 split manifest across all five subsets (45,373 task-level images, 44,050 scene clusters, with paired detection/segmentation scenes aligned into the same split).
- `dedup_split_summary.json`: Programmatic deduplication (MD5 checksums, flip-invariant dHash) and scene-cluster partitioning summary statistics.
