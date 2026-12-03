@echo off
set DATASET=swat
python sh_stream.py --policies none,naive_recal,cap2.0,cap1.1,capauto --seeds 42,43,44,45,46,47,48,49,50,51 --attack_hours 10 --tol 2
python summarize.py results\sh_stream_no_analysers_inj2-0.0_seeds*_auto*.json
