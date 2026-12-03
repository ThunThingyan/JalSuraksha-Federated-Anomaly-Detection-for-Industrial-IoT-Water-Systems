@echo off
rem Cap rule and baselines on WADI (9 line clients, 10-minute windows). Run from D:\Research\Self-Healing FL
rem WADI has no earlier labelled attacks, so D (longest attack to protect against) is an OPERATOR ASSUMPTION: 30 minutes,
rem with 20 and 60 minutes as sensitivity. The paper must say so.
set DATASET=wadi
set WADI_DIR=D:\Research\Self-Healing FL\WaDi.A1_9 Oct 2017\WADI.A1_9 Oct 2017
set WADI_CLIENTS=line
set WADI_DROP=
set S=42,43,44,45,46,47,48,49,50,51
set POL=none,naive_recal,cap2.0,capauto,rollq,ewma,periodic
set C=--win 600 --seeds %S% --tol 2 --tag wadirule

rem real attacks, trigger 4 windows (the earlier default), D = 30 min
python sh_stream.py --policies %POL% %C% --p 4 --attack_hours 0.5
rem shorter trigger (2 windows)
python sh_stream.py --policies none,naive_recal,cap2.0,capauto %C% --p 2 --attack_hours 0.5
rem sensitivity of the rule to the assumed longest attack
python sh_stream.py --policies capauto %C% --p 4 --attack_hours 0.33
python sh_stream.py --policies capauto %C% --p 4 --attack_hours 1.0
rem injected ramp and step drift on line 2 (inject_stage 2)
python sh_stream.py --policies %POL% %C% --p 4 --attack_hours 0.5 --inject_stage 2 --inject_sev 2.0
python sh_stream.py --policies %POL% %C% --p 4 --attack_hours 0.5 --inject_stage 2 --inject_sev 2.0 --inject_kind step
