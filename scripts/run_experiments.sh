#!/usr/bin/env bash
# GQA-Net thesis experiments E1-E7 and supplementary analyses S1-S4.
# Run from the repository root:  bash scripts/run_experiments.sh
set -e
cd "$(dirname "$0")/.."
D=data/heart.csv; P="--preset heart_fedesoriano"
python src/gqa_any_data_v2.py --data $D $P --train_fractions 0.1,0.25,0.5,1 --track_energy --out runs/E1_main
python src/gqa_any_data_v2.py --data $D $P --no_attention --track_energy --out runs/E2_no_attention
python src/gqa_any_data_v2.py --data $D $P --drop Cholesterol --out runs/E3_no_cholesterol
python src/gqa_any_data_v2.py --uci 519 --preset heart_failure_clinical --train_fractions 0.25,0.5,1 --out runs/E4_heart_failure_299
python src/gqa_any_data_v2.py --data $D $P --noise 0.01 --repeats 1 --out runs/E5_noise
python src/capacity_sweep.py --data $D $P --out runs/E6_capacity
python src/gqa_any_data_v2.py --uci 412 --preset z_alizadeh_sani --out runs/E7_z_alizadeh_sani
python src/stats_addon.py --out runs/E1_main runs/E2_no_attention runs/E3_no_cholesterol runs/E4_heart_failure_299 runs/E5_noise runs/E7_z_alizadeh_sani
# Supplementary analyses
python src/s1_protocols.py --data $D $P --out runs/S1_protocols
[ -f data/heart_1025.csv ] && python src/s2_duplicates.py --data data/heart_1025.csv --preset uci_heart --out runs/S2_duplicates
python src/s3_baselines.py --data $D $P --e1 runs/E1_main --e2 runs/E2_no_attention --out runs/S3_baselines
python src/s4_mitigations.py --data $D $P --out runs/S4_mitigations
