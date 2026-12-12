# Docker image for DiMMER (branch linh_dev)

Image: `linhltsafetyhub/dimmer-env:linh_dev` = `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` +
the exact Python packages of the linh_dev runs (torch 2.4.1, transformers 4.44.2, peft 0.12.0, torch_geometric 2.6.1).
It keeps RunPod's start script, so SSH works on RunPod as with the stock image. Code and data are not in the image.

## Start a pod
    bash docker/new_pod.sh linh_dimmer "NVIDIA GeForce RTX 4090"   # prints the ssh command and the sync command

or by hand on RunPod: image `linhltsafetyhub/dimmer-env:linh_dev`, GPU RTX 4090 or A6000, volume >= 60 GB at `/workspace`,
TCP port 22, env `PUBLIC_KEY=<your ssh public key>`. Local: `docker run --gpus all -it -v $PWD:/workspace linhltsafetyhub/dimmer-env:linh_dev`.

## Put code and data on it (from the lab machine)
    bash docker/pod_sync.sh <ip> <port> meld        # code + MELD features (Qwen cross-fitted + 4-encoder)
    bash docker/pod_sync.sh <ip> <port> iemocap     # code + IEMOCAP features

The features come from `/mnt/extra/fpt/nhut/dimmer_pod_backup/unpacked/` (`feats/`, `data/`, `runs/` exactly as on
the pods; the original tar archives are next to it). Raw corpora are not there: MELD is re-downloadable, IEMOCAP
is on the lab's Google Drive (see the pipeline scripts) and on the stopped pod `linh_dimmer_meld`.

## Continue
Every training script resumes: `scripts/train.py --resume <run dir>` (last.pt every epoch, unless `--no_last_ckpt`),
`scripts/train_llm.py --resume <run dir>`. The best configurations and commands are listed in
`results/linh_dev/README.md`; e.g. MELD best DiMMER:

    python scripts/train.py --data feats/meld_llmcf_aux.pkl --dataset meld --graph post --crf 1 --aux_aff 0.5 \
        --aux_shift 0.5 --crop 0.5 --crop_min 0.5 --seed 0 --tag mt_graph_post_crf1_aff05sh05_c05_llmcfonly
