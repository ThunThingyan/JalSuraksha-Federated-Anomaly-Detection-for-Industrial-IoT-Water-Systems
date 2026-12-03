@echo off
set DATASET=batadal
set BATADAL_DIR=D:\Research\Self-Healing FL\BATADAL
set S=42,43,44,45,46,47,48,49,50,51
set POL=none,naive_recal,shfl,cap2.0,cap8.0
echo ===== 1. Sanity check: can the plain federated detector see the attacks? =====
python fedavg_stage.py --scenarios clean --seeds 42
echo ===== 2. Real attacks, 10 seeds =====
python sh_stream.py --policies %POL% --seeds %S% --win 24 --p 3 --inject_stage 3
echo ===== 3. Injected pressure drift, 10 seeds =====
python sh_stream.py --policies %POL% --seeds %S% --win 24 --p 3 --inject_stage 3 --inject_sev 2.0
python sh_stream.py --policies %POL% --seeds %S% --win 24 --p 3 --inject_stage 3 --inject_sev 2.0 --inject_kind step
python summarize.py results\batadal_sh_stream_no_analysers_inj3-0.0_seeds42-43-44-45-46-47-48-49-50-51.json results\batadal_sh_stream_no_analysers_inj3-2.0_seeds42-43-44-45-46-47-48-49-50-51.json results\batadal_sh_stream_no_analysers_inj3-step-2.0_seeds42-43-44-45-46-47-48-49-50-51.json
