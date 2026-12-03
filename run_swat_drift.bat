@echo off
set DATASET=swat
python sh_stream.py --policies none,naive_recal,shfl,shfl_nojump,shfl_nocap --seeds 42,43,44,45,46,47,48,49,50,51 --inject_sev 1.0
echo Resting 5 minutes to let the laptop cool...
timeout /t 300
python sh_stream.py --policies none,naive_recal,shfl,shfl_nojump,shfl_nocap --seeds 42,43,44,45,46,47,48,49,50,51 --inject_sev 2.0
python summarize.py results\sh_stream_no_analysers_inj2-1.0_seeds42-43-44-45-46-47-48-49-50-51.json results\sh_stream_no_analysers_inj2-2.0_seeds42-43-44-45-46-47-48-49-50-51.json
