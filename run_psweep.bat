@echo off
rem Trigger sweep: how many suspect windows (P) before a client is recalibrated. capauto re-derives the cap for each P.
rem Run from D:\Research\Self-Healing FL. Results tagged p1, p2 ... so nothing is overwritten.
set S=42,43,44,45,46,47,48,49,50,51
set POL=none,naive_recal,capauto,cap2.0

rem ---- BATADAL (fast) ----
set DATASET=batadal
set BATADAL_DIR=D:\Research\Self-Healing FL\BATADAL
for %%P in (1 2 4 6) do python sh_stream.py --policies %POL% --seeds %S% --win 24 --p %%P --inject_stage 3 --attack_hours 109 --tol 2 --tag p%%P
for %%P in (1 2 4 6) do python sh_stream.py --policies %POL% --seeds %S% --win 24 --p %%P --inject_stage 3 --attack_hours 109 --tol 2 --inject_sev 2.0 --inject_kind step --tag p%%P
for %%P in (1 2 4 6) do python sh_stream.py --policies %POL% --seeds %S% --win 24 --p %%P --inject_stage 3 --attack_hours 109 --tol 2 --inject_sev 2.0 --tag p%%P

rem ---- SWaT (slow: about 15-20 min per line; let the laptop rest) ----
set DATASET=swat
for %%P in (4 16) do python sh_stream.py --policies %POL% --seeds %S% --p %%P --attack_hours 10 --tol 2 --tag p%%P
for %%P in (4 16) do python sh_stream.py --policies %POL% --seeds %S% --p %%P --attack_hours 10 --tol 2 --inject_sev 2.0 --inject_kind step --tag p%%P
