# VLM-Forge 3.2 model card

V3.2 used frozen local snapshots of Qwen3-VL-2B-Instruct (`89644892…`) as student and Qwen3-VL-4B-Instruct (`ebb281ec…`) as teacher. Model-weight licenses are tracked separately from data licenses. No weights are redistributed.

The only new persistent trained model is the bounded M1 LoRA bridge adapter (`d09b7c…`), retained in the heavy root as development evidence. It is not a promoted model, not evaluated for deployment, and not authorized as an M13 checkpoint. CP04 failure stopped all full M13 training.
