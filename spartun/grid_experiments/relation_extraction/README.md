# Relation extraction

Extract spatial relation triples from the stories (per-sentence extraction + coreference fix).
Serve a model with vLLM, then:

```bash
python extract_relations_pipeline.py --input stories.json --output relations.json --model <served-model>
```
