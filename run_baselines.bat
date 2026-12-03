@echo off
rem Standard drift-adaptation baselines vs bounded recalibration. Run from D:\Research\Self-Healing FL
rem Results get the tag "base" so earlier results are NOT overwritten.
set S=42,43,44,45,46,47,48,49,50,51
set P=none,naive_recal,cap2.0,capauto,rollq,ewma,cusum,freeze,periodic

rem ---- BATADAL (fast) ----
set DATASET=batadal
set BATADAL_DIR=D:\Research\Self-Healing FL\BATADAL
set C=--win 24 --p 3 --inject_stage 3 --attack_hours 109 --tol 2 --tag base
python sh_stream.py --policies %P% --seeds %S% %C%
python sh_stream.py --policies %P% --seeds %S% %C% --inject_sev 2.0
python sh_stream.py --policies %P% --seeds %S% %C% --inject_sev 2.0 --inject_kind step

rem ---- SWaT (slow: let the laptop rest between parts if it gets hot) ----
set DATASET=swat
set C=--attack_hours 10 --tol 2 --tag base
python sh_stream.py --policies %P% --seeds %S% %C%
python sh_stream.py --policies %P% --seeds %S% %C% --inject_sev 2.0
python sh_stream.py --policies %P% --seeds %S% %C% --inject_sev 2.0 --inject_kind step

python summarize.py results\batadal_sh_stream_*_base.json results\sh_stream_*_base.json
