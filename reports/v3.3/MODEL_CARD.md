# V3.3 model card

Research backend: Qwen3-VL-2B-Instruct student and Qwen3-VL-4B-Instruct teacher,
with exact revisions and complete snapshot manifests in CP01 qualification.
Model-weight licenses are separately recorded as Apache-2.0. No model or adapter
weights are redistributed in the local release.

The direct-utility student is a NEW 64-update bridge-SFT LoRA adapter on freshly
generated V3.3 development rows. The 4000-row bridge pool and the actual 64-update
training exposure are distinct. The teacher is frozen and NF4-quantized. Student
base arithmetic is BF16; trainable LoRA parameters are FP32. Utility perturbations
use cloned adapter states from one fixed student state, restored exactly for
every candidate. These adapters are development instruments, not deployment
models or confirmatory efficacy evidence.

Project qualification measured multimodal inference, current-policy generation,
full-distribution teacher scoring, token alignment, LoRA and disposable QLoRA
updates, adapter reload and VRAM on one RTX 4090 Laptop GPU. It does not claim
official TRL support for this backend. Conditional-option likelihood is validated
on synthetic development fixtures, not absolute MMLU or ARC capability scores.

The scientific loops are explicit PyTorch/Transformers/PEFT code. Qualification
imports TRL and records its installed version; it does not certify a TRL trainer
API for this VLM pair.

No supported claim is made for SOTA, production readiness, Apple deployment or
affiliation, device latency, multi-GPU performance or general safety. The final
technical report and claim ledger determine which scientific hypotheses were
actually reached and supported.
