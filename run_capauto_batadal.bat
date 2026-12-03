@echo off
set DATASET=batadal
set BATADAL_DIR=D:\Research\Self-Healing FL\BATADAL
set S=42,43,44,45,46,47,48,49,50,51
set C=--win 24 --p 3 --inject_stage 3
rem Longest attack in the PRIOR labelled data (BATADAL training dataset 2) is 109 hours; the test set is not used to set it.
python sh_stream.py --policies none,naive_recal,cap2.0,cap1.25,capauto --seeds %S% %C% --attack_hours 109 --tol 2
python sh_stream.py --policies capauto --seeds %S% %C% --attack_hours 24 --tol 2
python sh_stream.py --policies capauto --seeds %S% %C% --attack_hours 48 --tol 2
python sh_stream.py --policies capauto --seeds %S% %C% --attack_hours 200 --tol 2
python sh_stream.py --policies capauto --seeds %S% %C% --attack_hours 109 --tol 1.5
python sh_stream.py --policies capauto --seeds %S% %C% --attack_hours 109 --tol 3
python sh_stream.py --policies none,naive_recal,cap2.0,capauto --seeds %S% %C% --attack_hours 109 --tol 2 --inject_sev 2.0 --inject_kind step
python summarize.py results\batadal_sh_stream_no_analysers_inj3-0.0_seeds*_auto*.json results\batadal_sh_stream_no_analysers_inj3-step-2.0_seeds*_auto*.json
