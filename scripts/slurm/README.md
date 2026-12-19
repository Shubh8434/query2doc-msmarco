# SLURM job templates (UofT CS cluster)

Submit all jobs from the **project root** on a login host (`comps0.cs` … `comps3.cs`).

| File | Stage | GPU default | Notes |
|------|-------|-------------|-------|
| `interactive_gpu.sh` | setup/debug | RTX_A4500 | interactive shell; run `setup_env_cslab.sh` here the first time |
| `train_sft.sbatch` | Stage 2 (SFT) | RTX_A4500 (20GB) | LoRA; bump to 4090/A6000 for 1.5B full FT |
| `train_dpo.sbatch` | Stage 3 (DPO) | RTX_4090 (24GB) | holds policy+ref model → needs more VRAM |
| `eval_dl19.sbatch` | eval (all configs) | RTX_A4500 | one job = generate → reformulate → BM25 → trec_eval |

## GPU / VRAM reference (single GPU per node)

```
RTX_A6000  49GB   largest; use for 1.5B full FT or big batches
RTX_4090   24GB   strong default for DPO and 1.5B LoRA
RTX_A4500  20GB   most frequently idle; fine for 0.5B and eval
RTX_A4000  16GB   0.5B LoRA / QLoRA
RTX_A2000  12GB   0.5B QLoRA only
RTX_2080   8GB    tight; QLoRA + small batch
RTX_2070   8GB    tight; QLoRA + small batch
```

Override the card at submit time: `sbatch --constraint=RTX_4090 scripts/slurm/train_sft.sbatch`.

## Cluster rules baked into these templates

- **Request resources explicitly.** Default with a GPU is 1 core / 1 GB / 12 h — too small. Templates ask for cores, RAM, and a time limit.
- **Max wall time is 5 days** (`-t 5-00:00:00`). Jobs asking for more are never scheduled.
- **GPU billing is 16× CPU**, charged for the whole claim. Free the GPU as soon as the job ends.
- **Never** use `--get-user-env` or `--export=ALL,VAR=VALUE`; both break jobs here. The templates rely on `source scripts/activate_cslab.sh` instead to set up the environment.
- Logs go to `runs/slurm-<jobname>-<jobid>.{out,err}`.

## Monitoring

```bash
slurm_report -g          # GPU node availability (idle/mixed)
squeue -u $USER          # your queued/running jobs
sacct --format JobID,Partition,State,Elapsed,ExitCode   # history (on head node)
scancel <jobid>          # cancel a job
```
