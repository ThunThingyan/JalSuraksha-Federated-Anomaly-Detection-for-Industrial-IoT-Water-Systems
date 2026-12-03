@echo off
rem Do the baselines get better with other settings? (window 12/48, EWMA 0.05/0.3, refit every 12/48 windows)
set S=42,43,44,45,46,47,48,49,50,51
set DATASET=batadal
set BATADAL_DIR=D:\Research\Self-Healing FL\BATADAL
set C=--win 24 --p 3 --inject_stage 3 --seeds %S%
for %%W in (12 48) do python sh_stream.py --policies rollq --rq_win %%W %C% --tag rq%%W
for %%A in (0.05 0.3) do python sh_stream.py --policies ewma --ew_alpha %%A %C% --tag ew%%A
for %%R in (12 48) do python sh_stream.py --policies periodic --period %%R %C% --tag per%%R
for %%W in (12 48) do python sh_stream.py --policies rollq --rq_win %%W %C% --inject_sev 2.0 --inject_kind step --tag rq%%W
for %%A in (0.05 0.3) do python sh_stream.py --policies ewma --ew_alpha %%A %C% --inject_sev 2.0 --inject_kind step --tag ew%%A
for %%R in (12 48) do python sh_stream.py --policies periodic --period %%R %C% --inject_sev 2.0 --inject_kind step --tag per%%R
rem SWaT: only the real-attack file (slow)
set DATASET=swat
set C=--seeds %S%
for %%W in (12 48) do python sh_stream.py --policies rollq --rq_win %%W %C% --tag rq%%W
for %%A in (0.05 0.3) do python sh_stream.py --policies ewma --ew_alpha %%A %C% --tag ew%%A
for %%R in (12 48) do python sh_stream.py --policies periodic --period %%R %C% --tag per%%R
