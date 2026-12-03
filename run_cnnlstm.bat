@echo off
rem Stronger baseline: attention CNN-LSTM autoencoder (Liu-style) as the federated client model, same FedAvg, same thresholds, same recalibration policies.
rem Windows of SEQ=16 consecutive rows; conv (private) + LSTM/attention (shared) + linear decoder (private). Run from D:\Research\Self-Healing FL
rem STEP 1 (smoke test, a few minutes): BATADAL with 2 seeds. Send me the printed table before running the rest.
set P=none,naive_recal,cap2.0,capauto
set DATASET=batadal
set BATADAL_DIR=D:\Research\Self-Healing FL\BATADAL
python sh_stream.py --model cnnlstm --seq 16 --policies %P% --seeds 42,43 --win 24 --p 3 --inject_stage 3 --attack_hours 109 --tol 2 --tag cnnlstm_smoke
pause
rem STEP 2: BATADAL 10 seeds, then SWaT 3 seeds (SWaT is slow with a CNN-LSTM; expect an hour or more per seed).
python sh_stream.py --model cnnlstm --seq 16 --policies %P% --seeds 42,43,44,45,46,47,48,49,50,51 --win 24 --p 3 --inject_stage 3 --attack_hours 109 --tol 2 --tag cnnlstm
set DATASET=swat
python sh_stream.py --model cnnlstm --seq 16 --policies %P% --seeds 42,43,44 --attack_hours 10 --tol 2 --tag cnnlstm
