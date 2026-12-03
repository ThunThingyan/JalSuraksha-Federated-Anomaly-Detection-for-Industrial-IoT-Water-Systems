@echo off
rem D-sensitivity on SWaT: what if the operator's guess of the longest attack (D) is wrong?
rem Real SWaT attacks, trigger P = 8 windows of 30 min, G = 2. D is varied from 1 h to 40 h; the assumed value in the paper is 10 h.
rem   D = 1 h  -> cap 16   (D badly under-estimated: the cap is almost no limit, close to naive recalibration)
rem   D = 2.5 h -> cap 3.0
rem   D = 5 h   -> cap 1.74
rem   D = 10 h  -> cap 1.32 (paper setting; also runs none and naive for a paired comparison)
rem   D = 20 h  -> cap 1.15
rem   D = 40 h  -> cap 1.07 (D over-estimated: threshold moves slowly)
rem Run from D:\Research\Self-Healing FL. SWaT is slow (about 15-20 min per line), so expect about 2 hours. Results are tagged dsens.
set DATASET=swat
set S=42,43,44,45,46,47,48,49,50,51
set C=--seeds %S% --p 8 --tol 2 --tag dsens

python sh_stream.py --policies none,naive_recal,capauto --attack_hours 10 %C%
for %%D in (1 2.5 5 20 40) do python sh_stream.py --policies capauto --attack_hours %%D %C%
