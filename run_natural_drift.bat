@echo off
rem Natural-drift report: how much do the real attack-free windows drift away from the training data? No injection. Run from D:\Research\Self-Healing FL
set S=42,43,44
set DATASET=batadal
set BATADAL_DIR=D:\Research\Self-Healing FL\BATADAL
python sh_stream.py --policies none --seeds %S% --win 24 --p 3 --inject_stage 3 --report --tag natdrift
set DATASET=swat
python sh_stream.py --policies none --seeds %S% --report --tag natdrift
set DATASET=wadi
set WADI_DIR=D:\Research\Self-Healing FL\WaDi.A1_9 Oct 2017\WADI.A1_9 Oct 2017
set WADI_CLIENTS=line
set WADI_DROP=
python sh_stream.py --policies none --seeds %S% --win 600 --p 4 --report --tag natdrift
