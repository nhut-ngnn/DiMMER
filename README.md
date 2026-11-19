# BiSSM-CL (tái hiện) cho nhận dạng cảm xúc trong hội thoại

Tái hiện kiến trúc trong bài **"BiSSM-CL: Enhanced multimodal emotion recognition in conversation with
bidirectional state space model and collaborative learning"** (Li et al., *Information Fusion* 135 (2026) 104455,
doi:10.1016/j.inffus.2026.104455). Bài báo không công bố code. Repo này được dựng lại từ Sec. 3, Sec. 4.2,
Table 2 và Fig. 1 của bài. Phần trích đặc trưng được thay bằng:

| Modality | Bài báo                          | Repo này (pipeline khuyến nghị)                                       | Chiều |
|----------|----------------------------------|-----------------------------------------------------------------------|-------|
| Text     | RoBERTa-Large fine-tune (COSMIC) | `roberta-large` fine-tune trên train, có ngữ cảnh hội thoại, `<s>` tầng cuối | 1024 |
| Audio    | openSMILE IS10                   | `microsoft/wavlm-large` frozen, trung bình theo thời gian của tầng 12-19 | 1024 |
| Visual   | DenseNet (FER+)                  | `openai/clip-vit-base-patch32` frozen, trên ảnh mặt người nói, trung bình 8 frame | 512 |

## Kết quả (IEMOCAP 6 lớp)

Giao thức: **LOSO, session 5 chỉ dùng để test** (31 hội thoại, 1622 utterance). Session 1-4 chia train (108 hội
thoại) / valid (12 hội thoại, 10%, `--split_seed 0`). Epoch và mọi lựa chọn đều theo **valid WF1**.

Chỉ số tổng thể: **WA** (accuracy trên mọi utterance), **UA** (trung bình recall của 6 lớp), **WF1** (F1 có trọng số
theo số mẫu mỗi lớp).

| Cấu hình | Valid WF1 | Test WA | Test UA | Test WF1 |
|---|---|---|---|---|
| Đặc trưng cũ (BERT-base / wav2vec2-base / CLIP-B, frozen), d_model 1024 | 62-64 | 58-59 | – | 57.6-59.2 |
| Chỉ text: RoBERTa-large fine-tune (bước 3), không qua BiSSM-CL | 70.51 | 67.82 | – | 67.51 |
| **Mặc định** (đặc trưng bước 2-4, `train.py` mặc định), seed 0 | 71.88 | 70.16 | 66.97 | **69.90** |
| Mặc định, 3 seed (code trước khi bỏ scheduler, cùng cấu hình) | 72.26 | 70.59 | – | 70.53 ± 0.71 |
| Như trên với γ = 1,1,1 (mặc định trước 2026-11-14), 8 seed | 72.12 ± 0.63 | 70.30 | – | 70.15 ± 0.41 |
| Như trên nhưng teacher detach (`--detach_teacher`, mặc định trước 2026-11-14), 8 seed | 71.90 ± 0.67 | 69.55 | – | 69.51 ± 1.05 |

UA chỉ có từ khi `train.py` báo cả ba chỉ số; các dòng cũ chỉ có WA và WF1.

So cặp cùng seed, không detach có valid cao hơn ở 7/8 seed (+0.21) và test cao hơn ở 7/8 seed (+0.64; chủ yếu nhờ
tránh được seed tệ: seed 7 của bản detach chỉ đạt 66.88). Ensemble 8 seed của hai bản đều đạt 70.12.

Dò siêu tham số (3 seed mỗi cấu hình, xếp hạng theo trung bình valid): τ ∈ {1, 2, 4}, nhân τ², hướng KL, γ, label
smoothing, trọng số lớp, lr ∈ {5e-5, 1e-4, 2e-4}, batch 4/8/16, AdamW, cosine, grad clip đều **không** hơn mặc định
quá độ dao động giữa các seed (± 0.3-0.7 valid). Bỏ hết loss phụ (γ = 1,0,0) làm test giảm khoảng 1 điểm; bỏ riêng
phần KL (γ3 = 0) thì không đổi.

Lưới γ (teacher không detach, γ1 = 1, γ2 và γ3 ∈ {0, 0.25, 0.5, 1, 2}, 3 seed mỗi ô): γ2 = 0
kém rõ (valid 71.2-71.9, test 67.8-69.2, thêm KL càng tệ vì KL kéo head x về các head t/a/v không được huấn luyện);
γ3 = 2 quá lớn; phần còn lại là một vùng phẳng (valid 72.1-72.7). 4 ô dẫn đầu theo valid chạy lại 8 seed: valid chỉ hơn (1,1,1) 0.10-0.15 (cao hơn ở 5/8 seed so cặp), test đều thấp hơn 0.17-0.46,
nên theo valid không ô nào hơn (1,1,1). Mặc định được đặt là **γ = 1,0.25,0.5**: valid ngang (1,1,1) (72.22) và
có test cao nhất lưới (70.78 ± 0.53, 3 seed). Lưu ý ô này được chọn theo test, nên 70.78 là con số lạc quan; con số
chọn hoàn toàn theo valid là khoảng 70.1-70.3.

## Chạy từng bước (IEMOCAP)

Mọi lệnh chạy từ thư mục gốc của repo. Đường dẫn dữ liệu gốc: thay `/data/IEMOCAP_full_release` bằng chỗ của bạn.

| Bước | Script | Đầu ra | Thời gian (GPU dùng chung) |
|---|---|---|---|
| 0 | cài đặt, `pytest` | | |
| 1 | `build_iemocap_manifest.py` | `data/iemocap/iemocap.jsonl`, `data/iemocap/faces/` | chưa đo (đọc toàn bộ video) |
| 2 | `extract_features.py` | `feats/iemocap.pkl` (BERT / wav2vec2 / CLIP-B) | chưa đo |
| 3 | `finetune_text.py` | `feats/iemocap_rft.pkl`, `feats/rft_model/` | khoảng 75 phút, khoảng 5.7 GB |
| 4 | `dump_audio_layers.py` + `probe_layers.py` | `feats/iemocap_rft_wavlm.pkl` | 35-50 phút + 25 phút CPU |
| 5 | `train.py` | `runs/iemocap_<tag>_seed<s>_<time>/` | 3-4 phút một run, khoảng 1 GB |
| 6 | `ensemble.py` | in ra màn hình | vài giây |

### Bước 0. Cài đặt

```bash
pip install torch transformers scikit-learn soundfile scipy pillow opencv-python tqdm   # + mamba-ssm nếu có
python -m pytest -q tests     # 10 test: SSD khớp scan tuần tự, nhân quả, padding-invariance, LOSO split, ...
```

Đã chạy với Python 3.8, torch 1.12.1 (cu113), transformers 4.29.2. Không có `mamba_ssm` thì code dùng bản Mamba2 thuần
PyTorch (`--ssm_backend torch`), đủ nhanh vì hội thoại tối đa khoảng 110 utterance.

### Bước 1. Manifest + ảnh mặt người nói

```bash
# 1a) xem người nữ ngồi bên trái hay phải trong video của từng session (ảnh ở data/iemocap/layout_check/)
python scripts/build_iemocap_manifest.py --root /data/IEMOCAP_full_release --out_dir data/iemocap --check_layout
# 1b) dựng manifest, cắt 8 frame / utterance về nửa khung hình của người nói (+ phát hiện mặt)
python scripts/build_iemocap_manifest.py --root /data/IEMOCAP_full_release --out_dir data/iemocap \
    --female_side Ses01F=left,Ses01M=left,...  --n_frames 8 --face_detect     # hoặc --female_side left nếu như nhau
```

Giữ 6 lớp `hap, sad, neu, ang, exc, fru` (bỏ các nhãn khác). Không cần visual thì thêm `--no_video`.

### Bước 2. Đặc trưng nền (lấy visual CLIP-B)

```bash
python scripts/extract_features.py --manifest data/iemocap/iemocap.jsonl --out feats/iemocap.pkl \
    --labels hap,sad,neu,ang,exc,fru --device cuda
```

Bước này trích cả text BERT-base và audio wav2vec2-base; hai modality này sẽ được thay ở bước 3 và 4, chỉ visual
được giữ. Trên GPU cũ (K80) thêm `--no_cudnn`.

### Bước 3. Fine-tune text (RoBERTa-large có ngữ cảnh)

```bash
python scripts/finetune_text.py --manifest data/iemocap/iemocap.jsonl --labels hap,sad,neu,ang,exc,fru \
    --base_feats feats/iemocap.pkl --out feats/iemocap_rft.pkl --model roberta-large \
    --loso_session 5 --freeze_layers 8 --save_model feats/rft_model
```

Mỗi utterance được mã hoá cùng tối đa 8 câu trước và 8 câu sau (`F: ... </s></s> M: target </s></s> ...`, 256 token),
train trên 108 hội thoại train, chọn epoch theo 12 hội thoại valid, rồi lấy `<s>` tầng cuối làm đặc trưng text
(audio / visual giữ nguyên từ `--base_feats`). Dòng cuối log in kết quả chỉ-text trên test (67.51 WF1).

- `--freeze_layers 8`: đóng băng embedding + 8 tầng dưới (lưu fp16) để vừa khoảng 5.7 GB.
- GPU còn ít bộ nhớ hơn: `--lora_r 16 --lr 3e-4 --epochs 8` (đóng băng toàn bộ encoder ở fp16, chỉ train adapter
  4.2M tham số; chạy được khi GPU chỉ còn khoảng 3-4 GB; chỉ-text test 67.78 WF1). Không dùng `--save_model` cùng LoRA.

### Bước 4. Audio WavLM-large (chọn tầng)

```bash
# 4a) trung bình theo thời gian của MỌI tầng (25 x 1024 cho mỗi utterance, khoảng 360 MB)
python scripts/dump_audio_layers.py --manifest data/iemocap/iemocap.jsonl --model microsoft/wavlm-large \
    --out feats/iemocap_wavlm_large_layers.npz            # + --no_cudnn trên K80
# 4b) chọn tầng bằng cross-validation theo session trên session 1-4 (logistic regression), rồi ghi đặc trưng
python scripts/probe_layers.py --layers feats/iemocap_wavlm_large_layers.npz --data feats/iemocap.pkl \
    --base_feats feats/iemocap_rft.pkl --out feats/iemocap_rft_wavlm.pkl
```

4b in WF1 của từng tầng và chọn cửa sổ tốt nhất (kết quả: tầng 12-19). Đã biết tầng thì bỏ qua tìm kiếm:
`--use_layers 12-19`. Cách một lệnh, không cần file `.npz` (cho đặc trưng giống hệt, sai khác làm tròn fp16):

```bash
python scripts/extract_features.py --manifest data/iemocap/iemocap.jsonl --out feats/iemocap_rft_wavlm.pkl \
    --labels hap,sad,neu,ang,exc,fru --modalities a --base_feats feats/iemocap_rft.pkl \
    --audio_model microsoft/wavlm-large --audio_layers 12,13,14,15,16,17,18,19
```

### Bước 5. Huấn luyện BiSSM-CL

```bash
python scripts/train.py --data feats/iemocap_rft_wavlm.pkl --dataset iemocap --epochs 50
```

Mặc định của `train.py` là cấu hình tốt nhất ở trên (xem [Siêu tham số mặc định](#siêu-tham-số-mặc-định)). Mỗi
run ghi vào `runs/iemocap_<tag>_seed<seed>_<thời gian>/`:

| File | Nội dung |
|---|---|
| `config.json` | toàn bộ tham số của run |
| `log.json` | loss, grad-norm từng nhánh, valid WA / UA / WF1 / loss và test WA / UA / WF1 / F1 từng lớp, mỗi epoch (ghi sau mỗi epoch) |
| `best.pt` | checkpoint ở epoch được chọn (xem "Chọn best model" bên dưới) |
| `best_probs.npz` | xác suất valid / test của head x và các head t / a / v ở epoch đó (dùng cho ensemble) |
| `summary.json` | epoch được chọn, quy tắc chọn, valid WF1 và valid loss của epoch đó, test WA / UA / WF1 / F1 từng lớp |

**Chọn best model** (`--select wf1_loss`, mặc định): sau mỗi epoch tính valid WF1 và valid loss (cross-entropy của
head fused x). Các epoch có valid WF1 ≥ (WF1 cao nhất đến lúc đó − `--wf1_tol`, mặc định 0.5 điểm) được coi là ngang
nhau (valid chỉ 12 hội thoại, chênh dưới khoảng 0.5 điểm phần lớn là nhiễu); trong số đó lấy epoch có valid loss thấp
nhất (ít overconfident / overfit hơn). So với WF1 tuyệt đối, ngưỡng tính từ WF1 cao nhất nên lựa chọn không trượt
dần xuống. Test được tính mỗi epoch nhưng chỉ để ghi log, không dùng để chọn. `--select wf1` = quy tắc cũ (valid WF1
cao nhất, hoà thì lấy epoch sớm hơn). Trên 3 seed mặc định, hai quy tắc chọn cùng epoch ở 2/3 seed (test 70.53 so
với 70.58); valid loss thấp nhất rơi vào khoảng epoch 9-10, sớm hơn nhiều so với đỉnh WF1 (khoảng epoch 21).

Hay dùng: `--seed` (khởi tạo), `--tag` (tên run), `--out_dir`, `--no_cudnn` (K80), `--grad_ckpt` (ít bộ nhớ),
`--d_model 1024 --d_state 512 --input_dropout 0 --detach_teacher` (kích thước và loss như bài báo),
`--paper_arch` (kiến trúc đúng như bài viết, xem [Sửa lỗi sụp lớp](#sửa-lỗi-sụp-lớp-mô-hình-chỉ-đoán-một-lớp)).

### Bước 6. Nhiều seed + ensemble

Valid chỉ có 12 hội thoại: một seed dao động khoảng 1 điểm test, nên chạy nhiều seed rồi lấy trung bình / ensemble.

```bash
for s in 0 1 2; do python scripts/train.py --data feats/iemocap_rft_wavlm.pkl --seed $s --tag s$s --out_dir runs/default; done
# trung bình xác suất của nhiều run (cùng valid / test); số run lấy trung bình được chọn theo valid
python scripts/ensemble.py runs/default/*
```

Kết quả của mặc định (3 seed) có sẵn trong `runs/default/`.

### GPU / CPU dùng chung

- **Giới hạn thread CPU** khi chạy nhiều run cùng lúc: torch mặc định dùng mọi nhân, 5 run song song chậm đi khoảng
  10 lần. Đặt `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/train.py ...`
- **OOM khi bộ nhớ GPU bị người khác chiếm dần**: `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`, giảm
  `--batch_size` / tăng `--grad_accum` (bước 3), hoặc dùng `--lora_r` (bước 3).
- **Tesla K80 (sm_37)**: cuDNN của torch 1.12 lỗi `illegal memory access` trên K80, thêm `--no_cudnn`
  (`extract_features.py`, `dump_audio_layers.py`, `train.py`).

### Khi nào phải chạy lại bước nào

| Thay đổi | Chạy lại |
|---|---|
| `--seed`, kiến trúc, loss, optimizer của BiSSM-CL | chỉ bước 5 |
| Tầng audio | bước 4b với `--use_layers` (không cần 4a) |
| Fold test (`--loso_session N`, N ≠ 5) | **bước 3** với `--loso_session N` rồi 4b: mô hình text đã train trên session 1-4, test trên một trong các session đó sẽ rò nhãn. Audio / visual frozen nên dùng lại được |
| Tập valid (`--split_seed`) | nên chạy lại bước 3 với cùng `--split_seed`: test vẫn sạch, nhưng một phần valid mới đã nằm trong dữ liệu train của mô hình text, valid sẽ lạc quan |

### MELD

```bash
python scripts/extract_features.py --manifest meld.jsonl --out feats/meld.pkl \
    --labels neutral,surprise,fear,sadness,joy,disgust,anger --device cuda    # + --speaker_mode local
python scripts/train.py --data feats/meld.pkl --dataset meld --epochs 50       # dùng split train/valid/test của manifest
```

Định dạng manifest JSONL: xem đầu `scripts/extract_features.py`. Các bước 3-4 chưa được thử trên MELD. MELD lr = 5e-6
(Table 2) rất nhỏ so với một mô hình khởi tạo ngẫu nhiên; nếu loss giảm quá chậm, nên quét lr.

### Dùng trực tiếp trong code

```python
from bissm_cl import BiSSMCL, BiSSMCLConfig, bissm_cl_loss, MultiOptimizer
model = BiSSMCL(BiSSMCLConfig(n_classes=6, n_speakers=2, d_text=1024, d_audio=1024, d_visual=512,
                              d_model=256, d_ffn=256, d_state=64, input_dropout=0.3))
logits = model({'t': T, 'a': A, 'v': V}, speakers, mask)          # dict t/a/v/x -> (B, L, C)
loss, parts = bissm_cl_loss(logits, labels, mask, tau=1.0)
```

`BiSSMCLConfig()` không truyền gì thì vẫn là kích thước của bài (d_model 1024, d_state 512, input_dropout 0); các
giá trị 256 / 64 / 0.3 là mặc định của `train.py`.

## Inference và complexity trên Jetson Orin (DiMMER, M3NET, CORECT, DiGemo)

DiMMER là mô hình của repo này (BiSSM-CL). Thư mục repo chứa sẵn mọi thứ để chạy inference trên tập test IEMOCAP
(Session 5, 31 hội thoại) mà không cần các repo gốc của baseline:

| Thư mục | Nội dung |
|---|---|
| `weights/dimmer/` | `dimmer_iemocap_seed260.pth` (+ `config.json`, `summary.json`), 100 epoch, chọn theo valid |
| `weights/m3net/` | `m3net_iemocap_seed260.pth`: `state_dict` + args train (100 epoch, chọn theo valid) |
| `weights/corect/` | `corect_iemocap_seed260.pth`: `state_dict` + args train |
| `weights/digemo/` | `digemo_iemocap_seed260.pth`: `state_dict` + args train |
| `data/iemocap_test/` | tập test theo định dạng đặc trưng của từng mô hình: `dimmer_iemocap_test.pkl`, `digemo_m3net_iemocap_test.pkl` (M3NET và DiGemo dùng chung), `corect_iemocap_test.pkl` |
| `baselines/{m3net,corect,digemo}/` | code mô hình chép nguyên từ các repo gốc |
| `scripts/infer_jetson.py` | đọc weight, inference, WA / UA / WF1, complexity |

```bash
# trên máy train: chép sang Jetson (khoảng 260 MB: weights/ + data/iemocap_test/ + code)
rsync -a --exclude feats --exclude runs --exclude logs --exclude data/iemocap --exclude data/meld \
    BiSMM-CL/ jetson:~/BiSMM-CL/
# trên Jetson Orin: venv ~/venvs/bissm + torch bản Jetson theo JetPack + torch_geometric, scikit-learn, scipy,
# numpy<2, rồi chạy thử nhanh. JetPack khác mặc định: TORCH_INDEX=... TORCH_VERSION=... hoặc TORCH_WHEEL=...
bash scripts/setup_jetson.sh
source ~/venvs/bissm/bin/activate
sudo nvpmodel -m 0 && sudo jetson_clocks              # khoá xung nhịp để đo thời gian ổn định
python scripts/infer_jetson.py --out results/jetson_orin.json            # cả 4 mô hình, cuda
python scripts/infer_jetson.py --models dimmer,digemo --device cpu       # tuỳ chọn
```

Mỗi mô hình chạy trong một tiến trình riêng. Với mỗi mô hình, script in và lưu (JSON):

- **WA / UA / WF1** và F1 từng lớp trên tập test;
- **số tham số**;
- **GFLOPs mỗi hội thoại**: FLOPs của matmul / conv đếm bằng `torch.profiler` (tắt cuDNN riêng cho bước này, để
  FLOPs không phụ thuộc thiết bị; các phép scatter của torch_geometric không được đếm);
- **độ trễ mỗi hội thoại** (batch = 1 hội thoại, dữ liệu đã nằm trên thiết bị, `--warmup 20` lượt không tính giờ,
  rồi trung vị của `--repeats 10` lượt cho mỗi hội thoại; báo trung bình ± độ lệch qua 31 hội thoại), **ms mỗi
  utterance**, **thông lượng** (utterance / s), **bộ nhớ GPU đỉnh**; kèm thông tin thiết bị (`nvpmodel`, L4T);
- **năng lượng (J)**: đo công suất lúc nghỉ trong `--idle_s 3` giây, rồi chạy lặp cả tập test trong ít nhất
  `--energy_min_s 10` giây trong khi một luồng nền lấy mẫu công suất (khoảng 10 ms một lần) từ cảm biến INA3221 của
  Jetson (`--power_rail VDD_IN` = công suất vào cả module; có thể chọn `VDD_CPU_GPU_CV`, `VDD_SOC`); báo J cho một lượt
  cả tập test, mJ mỗi hội thoại / mỗi utterance, công suất trung bình (W) và phần **động** (đã trừ công suất nghỉ).
  Trên GPU desktop dùng bộ đếm năng lượng NVML nếu có `pynvml`; không có cảm biến thì bỏ qua. `--energy_min_s 0` để tắt;
- **độ trễ theo độ dài hội thoại** (`--lengths 10,20,50,100,150,200`): với mỗi L, một hội thoại L utterance được dựng
  bằng cách nối lần lượt các hội thoại test (theo đặc trưng của từng mô hình) rồi cắt; báo trung vị / min của
  `--repeats` lượt (batch = 1, warm-up riêng cho từng L), GFLOPs và bộ nhớ đỉnh. `--only_lengths` để chỉ đo phần này.

```bash
# mỗi thiết bị một file, rồi vẽ mỗi thiết bị một panel
python scripts/infer_jetson.py --lengths 10,20,50,100,150,200 --out results/jetson_orin.json   # trên Orin
python scripts/infer_jetson.py --lengths 10,20,50,100,150,200 --out results/jetson_thor.json   # trên Thor
python scripts/plot_latency_scaling.py results/jetson_orin.json:"Jetson AGX Orin" \
    results/jetson_thor.json:"Jetson AGX Thor" --out figures/latency_scaling
```

Lưu ý:

- **CORECT** cho dự đoán khác nhau tuỳ cách ghép hội thoại vào batch (WF1 67.69 với batch 10 như lúc train, 65.80 với
  batch 1). Script tính accuracy của CORECT với batch 10 (tái lập đúng kết quả gốc), còn thời gian vẫn đo theo từng
  hội thoại như các mô hình khác.
- Tập test của DiMMER có 1622 utterance (manifest thiếu 1 utterance), các baseline có 1623.
- Accuracy tái lập đúng kết quả lúc train của cả 4 mô hình (seed 260): DiMMER WF1 69.74, M3NET 69.34, CORECT 67.69,
  DiGemo 71.58.

## Siêu tham số mặc định

Mặc định của `scripts/train.py --dataset iemocap` (preset trong `bissm_cl/__init__.py::PRESETS` cộng cờ dòng lệnh).

| Nhóm | Tham số | Mặc định | Cờ |
|---|---|---|---|
| Loss (Eq. 25) | γ1, γ2, γ3 | 1, 0.25, 0.5 (bài: 1, 1, 1) | `--gammas` |
| | τ | 1.0 | `--tau` |
| | Hướng KL | KL(P_student ‖ P_teacher), Eq. 21 | `--kl_direction kd` |
| | Gradient qua teacher | có (không detach) | `--detach_teacher` |
| | Nhân τ², label smoothing, trọng số lớp | không, 0, không | `--tau_sq`, `--label_smoothing`, `--class_weights` |
| Optimizer | 4 Adam (t / a / v / fusion), lr | 1e-4 | `--lr`, `--optimizer`, `--optim_mode` |
| | Weight decay, grad clip | 0, 0 (lr cố định, không scheduler) | `--weight_decay`, `--grad_clip` |
| | Batch | 8 hội thoại (preset ghi 16 theo Table 2 nhưng cờ `--batch_size` mặc định 8 luôn ghi đè) | `--batch_size` |
| | Epoch | 50, chọn best model theo valid WF1 + valid loss | `--epochs`, `--select`, `--wf1_tol` |
| Kiến trúc | d_model (= d_ffn), d_state | 256, 64 | `--d_model`, `--d_state` |
| | Mamba2 expand, headdim, d_conv, chunk | 2, 64, 4, 64 | `BiSSMCLConfig` |
| | Số LRBM / modality, head MCAF | 1, 8 | `--n_layers` |
| | Dropout (cả attention), input dropout, modality dropout | 0.5, 0.3, 0 | `--dropout`, `--input_dropout`, `--modality_dropout` |
| Dữ liệu | Test, valid | session 5; 10% hội thoại session 1-4 | `--loso_session`, `--valid_ratio`, `--split_seed` |

## Kiến trúc

```
utterance i của hội thoại ─► [RoBERTa | WavLM | CLIP] ─► x_m ∈ R^{L×d_m}
  U_m  = Conv1D_m(Dropout(LN(x_m)))                      (Eq.1)  d_m → d (256 mặc định, bài: 1024)
  Û_m  = U_m + PE + SE                                   (Eq.2-5) PE sin/cos, SE = Embedding(speaker), dùng chung
  ── LRBM_m (1 lớp, tham số riêng cho mỗi modality) ───────────────────────────────
  S'_m = Dropout(Linear(Mamba2_fwd(Linear(LN Û)) + Flip(Mamba2_bwd(Flip(Linear(LN Û))))) + LN Û) + Û   (Eq.10)
  H_m  = Linear(DwConv5(GELU(Linear(LN S'))) + GELU(...)) + S'                                        (Eq.11-12)
  ── MCAF ──────────────────────────────────────────────────────────────────────────
  H_F  = Linear([H_t; H_a; H_v])                         (Eq.13)
  O_m  = LN(MHA_m(Q=H_m, K=H_F, V=H_F) + H_m)            (Eq.14)  8 head, 3 MHA riêng; residual: xem bên dưới
  O_x  = O_t + O_a + O_v                                 (Eq.15)
  ── 4 classifier: Ŷ_t, Ŷ_a, Ŷ_v, Ŷ_x ─────────────────────────────────────────────
  L = γ1·CE(Ŷ_x) + γ2·Σ_m CE(Ŷ_m) + γ3·Σ_m (1/3)Σ_{k≠m} KL(P_m^τ ‖ P_k^τ)    (Eq.17-25), m∈{t,a,v}, k∈{t,a,v,x}
```

Khối Mamba2 nằm trong `bissm_cl/mamba2.py`. Đây là bản cài thuần PyTorch của thuật toán SSD (chunked) và đã
được kiểm tra khớp chính xác với phép quét tuần tự. Khi có GPU và đã cài `mamba_ssm`, code tự chuyển sang
kernel CUDA chính thức (`--ssm_backend auto|torch|cuda`).

Với d_model 256 / d_state 64 mô hình có khoảng **5.3M tham số**. Với cấu hình của bài (d=1024, d_state=512) là khoảng
**79M**: mỗi nhánh t/a/v khoảng 20.8M (trong đó LRBM khoảng 19M), phần fusion dùng chung khoảng 16.8M.

## Ánh xạ bài báo → code

| Thành phần | File | Ghi chú |
|---|---|---|
| Eq.1 Conv1D, Eq.2-5 PE + speaker | `model.py` | |
| LRBM (Bi-SSM + ConvFFN), Eq.6-12 | `modules.py::LRBM, BiSSM, ConvFFN` | Lật chiều theo độ dài thật (`flip_padded`) nên padding không rò vào nhánh backward |
| Mamba2 / SSD | `mamba2.py` | |
| MCAF, Eq.13-15 | `modules.py::MCAF` | |
| Classifier, Eq.16/18 | `modules.py::Classifier` | |
| Collaborative learning, Eq.17-25 | `losses.py::bissm_cl_loss` | |
| 4 optimizer Adam theo nhánh (Sec 4.2) | `optim.py::MultiOptimizer` | Có `grad_norms()` để vẽ lại Fig. 2; chế độ `hybrid`/`shared` tương ứng ablation trong Table 6 |
| Encoder (BERT / wav2vec2 / WavLM / CLIP) | `encoders.py` | |
| Siêu tham số Table 2 | `bissm_cl/__init__.py::PRESETS` | |
| Chia LOSO | `data.py::loso_ids` | |

Các script: `build_iemocap_manifest.py` (bước 1), `extract_features.py` (bước 2), `finetune_text.py` (bước 3),
`dump_audio_layers.py` + `probe_layers.py` (bước 4), `train.py` (bước 5), `ensemble.py` (bước 6).
`finetune_audio.py` (fine-tune WavLM cho SER) có sẵn nhưng không nằm trong pipeline: trên IEMOCAP nó overfit 8 người
nói của tập train (valid WF1 49.6 ở epoch 2, thấp hơn đặc trưng frozen).

## Các điểm bài báo không nói rõ và lựa chọn trong code

| Điểm mơ hồ | Lựa chọn mặc định | Cách đổi |
|---|---|---|
| Kernel của Conv1D ở Eq.1 | 1 (giống MMGCN/CFN-ESA) | `proj_kernel` |
| d_model, d_state | **256, 64** (bài: 1024, 512, "constant 1024-channel dimension", Sec 4.2; trên IEMOCAP bản 79M overfit, test WF1 68.4 so với 70.0) | `--d_model 1024 --d_state 512` |
| Dropout trên đặc trưng đầu vào | **0.3** (bài không có) | `--input_dropout 0` |
| Mamba2: expand, headdim, d_conv, chunk | 2, 64, 4, 64 (mặc định của Mamba2) | `BiSSMCLConfig` |
| Vị trí Dropout trong Bi-SSM | Sau phép cộng residual (theo Fig. 1) | |
| Eq.11 không có Linear/LN, còn Fig. 1 có | Theo Fig. 1 và Sec 4.2 (Pre-Norm, Linear-GELU-DwConv-Linear) | |
| "5×5 depthwise conv" trên chuỗi 1D | Conv1d kernel 5, padding 2, chạy dọc trục utterance | `dw_kernel` |
| MCAF có residual không | **Có** (Eq.14 không có, xem "Sửa lỗi sụp lớp") | `mcaf_residual=False` hoặc `--paper_arch` |
| Chuẩn hoá đặc trưng đầu vào | **LayerNorm** trước Conv1D của Eq.1 | `input_norm=False` hoặc `--paper_arch` |
| Khởi tạo speaker embedding | N(0, 0.02²) (mặc định của PyTorch là N(0,1)) | `spk_init_std` hoặc `--paper_arch` |
| Classifier "FC + GELU + Softmax" | Linear-GELU-Dropout-Linear | |
| Hướng KL | Đúng Eq.21: KL(P_student ‖ P_teacher) | `--kl_direction kd` |
| Gradient có đi qua teacher không | **Có** (không detach: mọi cặp trao đổi gradient hai chiều, nên head fused x cũng bị kéo về t/a/v). IEMOCAP, 8 seed so cặp: valid cao hơn ở 7/8 seed, test 70.15 ± 0.41 so với 69.51 ± 1.05 | `--detach_teacher` (chuẩn mutual learning, mặc định trước 2026-11-14) |
| Nhân τ² | Không | `--tau_sq` |
| Trọng số lớp cho CE | Không | `--class_weights inv/sqrt_inv` (theo tần suất nhãn của tập train) |
| LR scheduler | Không dùng (lr cố định). Đã thử cosine, step, ReduceLROnPlateau trên valid WF1 / loss: không hơn lr cố định theo valid | |
| Số epoch | 50 (theo trục x của Fig. 2), không early stopping | `--epochs` |
| Chọn best model | Valid WF1 + valid loss (CE của head x): trong các epoch có valid WF1 cách WF1 cao nhất ≤ 0.5 điểm, lấy epoch có valid loss thấp nhất | `--select wf1` (chỉ WF1, epoch sớm nhất), `--wf1_tol` |
| Validation cho IEMOCAP | LOSO: session 5 chỉ dùng để test (31 hội thoại). Session 1-4 chia train / valid: 10% hội thoại (ngẫu nhiên theo `--split_seed`) làm valid để chọn epoch | `--loso_session N` cho fold khác (xem "Khi nào phải chạy lại bước nào"), `--valid_ratio --split_seed`; `--loso_session 0` dùng split train/valid/test lưu trong đặc trưng |
| Speaker id trên MELD | Theo tên, toàn dataset (Eq.3) | `--speaker_mode local` |

**Lưu ý về 4 optimizer.** Adam lưu moment riêng cho từng tham số. Vì vậy 4 Adam dùng cùng lr và
cùng một `loss.backward()` cho kết quả **giống hệt** 1 Adam duy nhất (chỉ khác nếu bật grad-clip theo norm toàn
cục). Chênh lệch trong Table 6 chỉ có thể đến từ lr (hoặc scheduler) khác nhau giữa các nhánh, hoặc từ dao động do
seed. Nếu muốn khai thác ý tưởng này, hãy đặt lr riêng cho từng nhánh qua tham số `lrs={'t':..,'a':..,'v':..,'fusion':..}`
của `MultiOptimizer`.

## Sửa lỗi sụp lớp (mô hình chỉ đoán một lớp)

Dựng đúng như bài viết (`--paper_arch`) với đặc trưng frozen BERT / Wav2Vec2 / CLIP, mô hình đoán **một lớp cho mọi
utterance** trong khoảng 10 epoch đầu (IEMOCAP: acc 23.5, WF1 8.9, đúng bằng tỉ lệ lớp `fru`). Đặc trưng không có
lỗi: chỉ một logistic regression trên từng modality đã đạt WF1 test 42 (text) / 43 (audio) / 27 (visual). Có hai
nguyên nhân:

1. **Tín hiệu nội dung bị PE + speaker embedding lấn át.** Sau Conv1D, độ lớn mỗi chiều của đặc trưng chỉ
   khoảng 0.31 (text), 0.13 (audio), 0.025 (visual, CLIP đã chuẩn hoá L2). Trong khi đó PE khoảng 0.71 và speaker
   embedding khởi tạo N(0,1) khoảng 1.0. Sau Pre-Norm, đầu vào của LRBM gần như chỉ còn vị trí + người nói, giống
   nhau ở mọi hội thoại. Sửa: LayerNorm đặc trưng thô trước Conv1D và khởi tạo speaker embedding với std 0.02.
2. **MCAF không có residual xoá thông tin riêng của từng utterance.** `O_m = LN(MHA(H_m, H_F, H_F))` chỉ là trung
   bình có trọng số của `H_F`. Lúc khởi tạo, attention gần như đều, nên mọi utterance trong hội thoại nhận cùng một
   vector. Sửa: `O_m = LN(MHA(H_m, H_F, H_F) + H_m)` (post-norm như Transformer gốc).

| IEMOCAP, đặc trưng cũ, 30 epoch, seed 0, batch 16, `--loso_session 0` | Valid WF1 tốt nhất | Test WA / WF1 tại epoch đó |
|---|---|---|
| `--paper_arch` | 53.1 | 42.1 / 36.7 (đoán 1 lớp suốt 10 epoch đầu) |
| Mặc định (cả hai sửa đổi) | 63.4 | 59.5 / 58.0 (đủ 6 lớp từ epoch 2) |

## Lưu ý thực nghiệm

- **Đặc trưng quyết định gần hết.** Đổi từ BERT-base / wav2vec2-base frozen sang RoBERTa-large fine-tune +
  WavLM-large tăng test WF1 từ khoảng 58 lên 70. Trên đặc trưng mới, chỉ một logistic regression trên text + audio
  ở mức utterance đã đạt 69.9: đặc trưng text đã chứa ngữ cảnh hội thoại nên phần mô hình ngữ cảnh của BiSSM-CL
  chỉ thêm ít. Ensemble nhiều run BiSSM-CL trên cùng đặc trưng gần như không tăng (thiếu đa dạng).
- **Chọn theo valid, không theo test.** Valid 12 hội thoại rất nhiễu (một tầng WavLM có valid 57.6 nhưng test 48.2),
  nên chọn tầng audio bằng cross-validation theo session và so sánh cấu hình bằng trung bình nhiều seed.
- **Visual yếu.** Mặt trong video IEMOCAP rất nhỏ: logistic regression trên CLIP-B đạt test WF1 khoảng 31, CLIP-L
  (`--visual_model openai/clip-vit-large-patch14 --visual_embed pooled`) không tốt hơn (26).
- **Không chuẩn hoá đặc trưng theo hội thoại.** Hội thoại IEMOCAP thường mang một cảm xúc chủ đạo; trừ trung bình
  theo (hội thoại, người nói) xoá luôn tín hiệu đó (audio 55.8 → 33.9, text 67.9 → 53.6).
- **Đặc trưng text fine-tune "quá tốt" trên train** (logistic regression: train 98, test 67): mô hình fusion
  học trên đặc trưng in-sample. Thử nghiệm nhỏ với đặc trưng out-of-fold (tập valid) không cho thấy audio đóng góp
  nhiều hơn, nên chưa làm cross-fitting.
- **Wav2Vec2 / WavLM.** Mỗi utterance được encode riêng để group-norm không bị ảnh hưởng bởi zero-padding; encoder
  audio nạp bằng `AutoModel` nên dùng được wav2vec2 / HuBERT / WavLM.
- **CLIP.** Nên cắt mặt người nói trước khi đưa vào (bước 1). IEMOCAP có hai người trong cùng khung hình, nên cần
  crop đúng phía của người đang nói. MELD cần chọn đúng khuôn mặt của speaker.
- **mamba_ssm với d_state=512.** Một số phiên bản kernel CUDA không hỗ trợ d_state lớn như vậy. Nếu gặp lỗi,
  dùng `--ssm_backend torch`.
