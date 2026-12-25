# Chronicle Stage 1 & Stage 2 SFT

Directly loads the HuggingFace Parquet datasets (`stage1_sft/` and `stage2_coordination_sft/`) and trains with `mcpmft`.

```bash
python train_sft.py --config configs/stage1_sft.yaml --data-dir ./huggingface/stage1_sft
python train_sft.py --config configs/stage2_sft.yaml --data-dir ./huggingface/stage2_coordination_sft
```
