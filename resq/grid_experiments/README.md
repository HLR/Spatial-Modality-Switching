# ReSQ grid pipeline

End-to-end ReSQ pipeline (`resq_md.py`). Serve a model with vLLM, then:

```bash
VLLM_MODEL=<served-model> RESQ_GRID_BACKEND=vllm python resq_md.py
```
`RESQ_GRID_BACKEND=openai` builds grids with GPT instead. See `../README.md` for config.
