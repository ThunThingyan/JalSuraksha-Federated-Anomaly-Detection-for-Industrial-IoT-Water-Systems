@echo off
set DATASET=swat
python sh_stream.py --policies none,naive_recal,shfl,shfl_nojump,shfl_nocap --seeds 42,43,44,45,46,47,48,49,50,51
python summarize.py results\sh_stream_no_analysers_inj2-0.0_seeds42-43-44-45-46-47-48-49-50-51.json
