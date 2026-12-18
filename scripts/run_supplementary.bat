@echo off
REM Supplementary analyses S1-S4 (classical models only, a few minutes in total).
REM Run from the repository root after E1 and E2:  scripts\run_supplementary.bat
cd /d "%~dp0\.."

REM S1  Evaluation protocol: repeated CV vs one split vs SMOTE before/after splitting
python src\s1_protocols.py --data data\heart.csv --preset heart_fedesoriano --out runs\S1_protocols

REM S2  Duplicate records in the 1,025-record heart file
if exist data\heart_1025.csv python src\s2_duplicates.py --data data\heart_1025.csv --preset uci_heart --out runs\S2_duplicates

REM S3  Stronger classical baselines on the thesis folds
python src\s3_baselines.py --data data\heart.csv --preset heart_fedesoriano --e1 runs\E1_main --e2 runs\E2_no_attention --out runs\S3_baselines

REM S4  Threshold for women and training on measured cholesterol
python src\s4_mitigations.py --data data\heart.csv --preset heart_fedesoriano --out runs\S4_mitigations

echo Done.
pause
