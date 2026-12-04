# Week08 lineage match: data -> baselines -> bi/cross -> compare
$ErrorActionPreference = "Stop"
$py = if (Test-Path "C:\Users\Qiany\miniconda3\python.exe") {
  "C:\Users\Qiany\miniconda3\python.exe"
} else { "python" }

Set-Location $PSScriptRoot

& $py data/build_pairs.py --train_n 10000 --val_n 1000 --test_n 1000 --pos_rate 0.30 --seed 42
& $py baseline/edit_distance.py
& $py baseline/bm25.py
& $py baseline/tfidf_svm.py
& $py biencoder/train.py --loss cosine  --epochs 3 --num_hidden_layers 4 --batch_size 32 --max_length 128 --seed 42
& $py biencoder/train.py --loss triplet --epochs 3 --num_hidden_layers 4 --batch_size 32 --max_length 128 --seed 42
& $py crossencoder/train.py --epochs 3 --num_hidden_layers 4 --batch_size 16 --max_length 256 --seed 42 --select_metric pos_f1
& $py eval/compare_lineage.py
