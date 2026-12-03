@echo off
rem Fast-adaptation rule: a client suspect for more than K x (longest known attack) is drifting -> one UNCAPPED recalibration.
rem Run from D:\Research\Self-Healing FL. Results are tagged "fast"/"fastk..." so nothing is overwritten.
set S=42,43,44,45,46,47,48,49,50,51
set P=none,naive_recal,cap2.0,capauto,cap2.0_fast,capauto_fast,rollq

rem ---- BATADAL (fast) ----
set DATASET=batadal
set BATADAL_DIR=D:\Research\Self-Healing FL\BATADAL
set C=--win 24 --p 3 --inject_stage 3 --attack_hours 109 --tol 2 --seeds %S%
python sh_stream.py --policies %P% %C% --tag fast
python sh_stream.py --policies %P% %C% --inject_sev 2.0 --tag fast
python sh_stream.py --policies %P% %C% --inject_sev 2.0 --inject_kind step --tag fast
rem sensitivity to K (1.5 and 3 times the longest attack)
for %%K in (1.5 3) do python sh_stream.py --policies capauto_fast %C% --fast_k %%K --tag fastk%%K
for %%K in (1.5 3) do python sh_stream.py --policies capauto_fast %C% --fast_k %%K --inject_sev 2.0 --inject_kind step --tag fastk%%K

rem ---- SWaT (slow: let the laptop rest between parts) ----
set DATASET=swat
set C=--attack_hours 10 --tol 2 --seeds %S%
python sh_stream.py --policies %P% %C% --tag fast
python sh_stream.py --policies %P% %C% --inject_sev 2.0 --tag fast
python sh_stream.py --policies %P% %C% --inject_sev 2.0 --inject_kind step --tag fast
