@echo off
rem Published-method-style baseline: federated detector with Top-k update sparsification (10% of update entries per client per round) and a static threshold
rem (the setup of Liu et al., IEEE IoT Journal, with our autoencoder instead of their attention CNN-LSTM), next to the same detector with bounded recalibration.
rem Run from D:\Research\Self-Healing FL
set S=42,43,44,45,46,47,48,49,50,51
set P=none,naive_recal,capauto
set DATASET=batadal
set BATADAL_DIR=D:\Research\Self-Healing FL\BATADAL
python sh_stream.py --policies %P% --seeds %S% --win 24 --p 3 --inject_stage 3 --attack_hours 109 --tol 2 --topk 0.1 --tag liu
set DATASET=swat
python sh_stream.py --policies %P% --seeds %S% --attack_hours 10 --tol 2 --topk 0.1 --tag liu
set DATASET=wadi
set WADI_DIR=D:\Research\Self-Healing FL\WaDi.A1_9 Oct 2017\WADI.A1_9 Oct 2017
set WADI_CLIENTS=line
set WADI_DROP=
python sh_stream.py --policies %P% --seeds %S% --win 600 --p 4 --attack_hours 0.5 --tol 2 --topk 0.1 --tag liu
