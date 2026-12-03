@echo off
rem Weight fine-tuning baselines (ft, ft_guard) + CUSUM tuning grid vs bounded recalibration. Run from D:\Research\Self-Healing FL
rem ft       = each client fine-tunes its own network every 24 windows on its last 24 windows of unlabelled data, then resets its threshold
rem ft_guard = same, but windows that looked suspect are left out of the fine-tuning data
rem cusum:K:H = CUSUM with slack K and limit H (grid below; the default is 0.5 / 4). The grid is picked on the TEST data = favourable to the baseline.
set S=42,43,44,45,46,47,48,49,50,51
set G=cusum:0.25:4,cusum:0.25:8,cusum:0.25:16,cusum:0.5:8,cusum:0.5:16,cusum:1.0:4,cusum:1.0:8,cusum:1.0:16
set P=none,cap2.0,capauto,ft,ft_guard,cusum,%G%

rem ---- BATADAL (fast) ----
set DATASET=batadal
set BATADAL_DIR=D:\Research\Self-Healing FL\BATADAL
set C=--win 24 --p 3 --inject_stage 3 --attack_hours 109 --tol 2 --tag ftcusum
python sh_stream.py --policies %P% --seeds %S% %C%
python sh_stream.py --policies %P% --seeds %S% %C% --inject_sev 2.0 --inject_kind step

rem ---- SWaT (slow) ----
set DATASET=swat
set C=--attack_hours 10 --tol 2 --tag ftcusum
python sh_stream.py --policies %P% --seeds %S% %C%

rem ---- WADI ----
set DATASET=wadi
set WADI_DIR=D:\Research\Self-Healing FL\WaDi.A1_9 Oct 2017\WADI.A1_9 Oct 2017
set WADI_CLIENTS=line
set WADI_DROP=
set C=--win 600 --p 4 --attack_hours 0.5 --tol 2 --tag ftcusum
python sh_stream.py --policies %P% --seeds %S% %C%
