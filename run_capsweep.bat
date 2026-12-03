@echo off
set DATASET=swat
python sh_stream.py --policies none,naive_recal,cap1.25,cap1.5,cap2.0,cap3.0,cap4.0,cap8.0 --seeds 42,43,44,45,46,47,48,49,50,51
echo Resting 5 minutes...
timeout /t 300
python sh_stream.py --policies none,naive_recal,cap1.25,cap1.5,cap2.0,cap3.0,cap4.0,cap8.0 --seeds 42,43,44,45,46,47,48,49,50,51 --inject_kind step --inject_sev 2.0
python summarize.py results\sh_stream_no_analysers_inj2-0.0_seeds42-43-44-45-46-47-48-49-50-51.json results\sh_stream_no_analysers_inj2-step-2.0_seeds42-43-44-45-46-47-48-49-50-51.json
