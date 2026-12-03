@echo off
rem Model-poisoning defences: FedAvg vs update screen vs median vs Krum vs trimmed mean vs FedProx. 10 seeds. Run from D:\Research\Self-Healing FL
set S=42,43,44,45,46,47,48,49,50,51
set DATASET=swat
for %%G in (fedavg screen median krum trimmed) do python fedavg_stage.py --scenarios clean,poison_model --agg %%G --seeds %S%
python fedavg_stage.py --scenarios clean,poison_model --agg fedavg --mu 0.1 --seeds %S%
