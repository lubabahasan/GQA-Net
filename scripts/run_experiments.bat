@echo off
REM ================================================================================
REM GQA-Net thesis experiments E1-E7 and statistics. Run from the repository root:
REM     scripts\run_experiments.bat
REM Put heart.csv in the data folder first (see data\README.md).
REM E4 and E7 download their data from UCI and need internet.
REM Each run writes its own folder under runs\. Times are for a laptop CPU.
REM ================================================================================
cd /d "%~dp0\.."

REM E1  Main study with learning curve and energy tracking (about 2-3 h)
python src\gqa_any_data_v2.py --data data\heart.csv --preset heart_fedesoriano --train_fractions 0.1,0.25,0.5,1 --track_energy --out runs\E1_main

REM E2  Attention off (uniform feature weights)
python src\gqa_any_data_v2.py --data data\heart.csv --preset heart_fedesoriano --no_attention --track_energy --out runs\E2_no_attention

REM E3  Cholesterol and its missing flag removed
python src\gqa_any_data_v2.py --data data\heart.csv --preset heart_fedesoriano --drop Cholesterol --out runs\E3_no_cholesterol

REM E4  Heart Failure Clinical Records, 299 patients (UCI 519)
python src\gqa_any_data_v2.py --uci 519 --preset heart_failure_clinical --train_fractions 0.25,0.5,1 --out runs\E4_heart_failure_299

REM E5  1% depolarising noise on every qubit (density-matrix simulation, so one repeat)
python src\gqa_any_data_v2.py --data data\heart.csv --preset heart_fedesoriano --noise 0.01 --repeats 1 --out runs\E5_noise

REM E6  Size sweep: circuit depth L=1..5, twin width h=1..16 (about 3 h; add --resume to continue)
python src\capacity_sweep.py --data data\heart.csv --preset heart_fedesoriano --out runs\E6_capacity

REM E7  Z-Alizadeh Sani, 303 patients, 54 features, 4 qubits (UCI 412)
python src\gqa_any_data_v2.py --uci 412 --preset z_alizadeh_sani --out runs\E7_z_alizadeh_sani

REM Corrected resampled t-tests, equivalence tests (TOST) and subgroup analysis
python src\stats_addon.py --out runs\E1_main runs\E2_no_attention runs\E3_no_cholesterol runs\E4_heart_failure_299 runs\E5_noise runs\E7_z_alizadeh_sani

echo Done.
pause
