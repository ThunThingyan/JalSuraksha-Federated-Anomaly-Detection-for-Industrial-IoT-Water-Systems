@echo off
rem Where the cap should matter: SWaT with a SHORT trigger. The full-trigger run (P = 8) showed D barely matters because 8 suspect windows already block absorption.
rem P = 2 and P = 1 with D too small (1 h), the paper value (10 h) and too large (40 h). Run from D:\Research\Self-Healing FL. About 2 hours.
set DATASET=swat
set S=42,43,44,45,46,47,48,49,50,51
for %%P in (2 1) do for %%D in (1 10 40) do python sh_stream.py --policies capauto --attack_hours %%D --seeds %S% --p %%P --tol 2 --tag dsensP%%P
