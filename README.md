# BiSSM-CL (tái hiện) với encoder Wav2Vec2.0 / BERT / CLIP

Tái hiện kiến trúc trong bài **"BiSSM-CL: Enhanced multimodal emotion recognition in conversation with
bidirectional state space model and collaborative learning"** (Li et al., *Information Fusion* 135 (2026) 104455,
doi:10.1016/j.inffus.2026.104455). Bài báo không công bố code. Repo này được dựng lại từ Sec. 3, Sec. 4.2,
Table 2 và Fig. 1 của bài. Phần trích đặc trưng được thay bằng:

| Modality | Bài báo                         | Repo này (mặc định)                         | Chiều |
|----------|---------------------------------|---------------------------------------------|-------|
| Text     | RoBERTa-Large fine-tune (COSMIC)| `bert-base-uncased`, frozen, [CLS]          | 768   |
| Audio    | openSMILE IS10                  | `facebook/wav2vec2-base`, frozen, mean-pool | 768   |
| Visual   | DenseNet (FER+)                 | `openai/clip-vit-base-patch32`, frozen, trung bình K frame | 512 |

## Kiến trúc

```
utterance i của hội thoại ─► [BERT | Wav2Vec2 | CLIP] (frozen) ─► x_m ∈ R^{L×d_m}
  U_m  = Conv1D_m(x_m)                                   (Eq.1)  d_m → d=1024
  Û_m  = U_m + PE + SE                                   (Eq.2-5) PE sin/cos, SE = Embedding(speaker), dùng chung
  ── LRBM_m (1 lớp, tham số riêng cho mỗi modality) ───────────────────────────────
  S'_m = Dropout(Linear(Mamba2_fwd(Linear(LN Û)) + Flip(Mamba2_bwd(Flip(Linear(LN Û))))) + LN Û) + Û   (Eq.10)
  H_m  = Linear(DwConv5(GELU(Linear(LN S'))) + GELU(...)) + S'                                        (Eq.11-12)
  ── MCAF ──────────────────────────────────────────────────────────────────────────
  H_F  = Linear([H_t; H_a; H_v])                         (Eq.13)
  O_m  = LN(MHA_m(Q=H_m, K=H_F, V=H_F))                  (Eq.14)  8 head, 3 MHA riêng
  O_x  = O_t + O_a + O_v                                 (Eq.15)
  ── 4 classifier: Ŷ_t, Ŷ_a, Ŷ_v, Ŷ_x ─────────────────────────────────────────────
  L = γ1·CE(Ŷ_x) + γ2·Σ_m CE(Ŷ_m) + γ3·Σ_m (1/3)Σ_{k≠m} KL(P_m^τ ‖ P_k^τ)    (Eq.17-25), m∈{t,a,v}, k∈{t,a,v,x}
```

Khối Mamba2 nằm trong `bissm_cl/mamba2.py`. Đây là bản cài thuần PyTorch của thuật toán SSD (chunked) và đã
được kiểm tra khớp chính xác với phép quét tuần tự. Khi có GPU và đã cài `mamba_ssm`, code tự chuyển sang
kernel CUDA chính thức (`--ssm_backend auto|torch|cuda`).

Với cấu hình của bài (d=1024, d_state=512) mô hình có khoảng **79M tham số**: mỗi nhánh t/a/v khoảng 20.8M
(trong đó LRBM khoảng 19M), phần fusion dùng chung khoảng 16.8M.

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
| Encoder frozen | `encoders.py` | |
| Siêu tham số Table 2 | `bissm_cl/__init__.py::PRESETS` | |

## Các điểm bài báo không nói rõ và lựa chọn trong code

| Điểm mơ hồ | Lựa chọn mặc định | Cách đổi |
|---|---|---|
| Kernel của Conv1D ở Eq.1 | 1 (giống MMGCN/CFN-ESA) | `proj_kernel` |
| d_model | 1024 ("constant 1024-channel dimension", Sec 4.2) | `--d_model` |
| Mamba2: expand, headdim, d_conv, chunk | 2, 64, 4, 64 (mặc định của Mamba2) | `BiSSMCLConfig` |
| Vị trí Dropout trong Bi-SSM | Sau phép cộng residual (theo Fig. 1) | |
| Eq.11 không có Linear/LN, còn Fig. 1 có | Theo Fig. 1 và Sec 4.2 (Pre-Norm, Linear-GELU-DwConv-Linear) | |
| "5×5 depthwise conv" trên chuỗi 1D | Conv1d kernel 5, padding 2, chạy dọc trục utterance | `dw_kernel` |
| MCAF có residual không | Không (đúng Eq.14) | `mcaf_residual=True` |
| Classifier "FC + GELU + Softmax" | Linear-GELU-Dropout-Linear | |
| Hướng KL | Đúng Eq.21: KL(P_student ‖ P_teacher) | `--kl_direction kd` |
| Gradient có đi qua teacher không | Không (detach, theo chuẩn mutual learning) | `--no_detach_teacher` |
| Nhân τ² | Không | `tau_sq=True` |
| LR scheduler | none | `--scheduler cosine/step` |
| Số epoch | 50 (theo trục x của Fig. 2) | `--epochs` |
| Validation cho IEMOCAP | 10% hội thoại train, chia sẵn trong manifest (train/valid/test) | `build_iemocap_manifest.py --valid_ratio --seed` |
| Speaker id trên MELD | Theo tên, toàn dataset (Eq.3) | `--speaker_mode local` |

**Lưu ý về 4 optimizer.** Adam lưu moment riêng cho từng tham số. Vì vậy 4 Adam dùng cùng lr, cùng scheduler và
cùng một `loss.backward()` cho kết quả **giống hệt** 1 Adam duy nhất (chỉ khác nếu bật grad-clip theo norm toàn
cục). Chênh lệch trong Table 6 chỉ có thể đến từ lr hoặc scheduler khác nhau giữa các nhánh, hoặc từ dao động do
seed. Nếu muốn khai thác ý tưởng này, hãy đặt lr riêng cho từng nhánh qua tham số `lrs={'t':..,'a':..,'v':..,'fusion':..}`
của `MultiOptimizer`.

## Cách dùng

```bash
pip install torch transformers scikit-learn soundfile scipy pillow opencv-python tqdm  # + mamba-ssm nếu có GPU
python -m pytest -q tests        # 8 test: SSD khớp scan tuần tự, tính nhân quả, padding-invariance, ...

# 1) Trích đặc trưng từ manifest JSONL (định dạng mô tả trong scripts/extract_features.py)
python scripts/extract_features.py --manifest iemocap.jsonl --out feats/iemocap.pkl \
    --labels hap,sad,neu,ang,exc,fru --device cuda
python scripts/extract_features.py --manifest meld.jsonl --out feats/meld.pkl \
    --labels neutral,surprise,fear,sadness,joy,disgust,anger --device cuda

# 2) Huấn luyện với siêu tham số Table 2
python scripts/train.py --data feats/iemocap.pkl --dataset iemocap --epochs 50
python scripts/train.py --data feats/meld.pkl    --dataset meld    --epochs 50
```

Dùng trực tiếp trong code:

```python
from bissm_cl import BiSSMCL, BiSSMCLConfig, bissm_cl_loss, MultiOptimizer
model = BiSSMCL(BiSSMCLConfig(n_classes=6, n_speakers=2))
logits = model({'t': T, 'a': A, 'v': V}, speakers, mask)          # dict t/a/v/x -> (B, L, C)
loss, parts = bissm_cl_loss(logits, labels, mask, tau=1.0)
```

## Lưu ý thực nghiệm

- **Kết quả sẽ khác bài báo.** Text là modality mạnh nhất (Table 7), và bài dùng RoBERTa-Large *fine-tune* theo
  COSMIC. BERT-base frozen với [CLS] thường yếu hơn đáng kể. Có thể cải thiện bằng `--text_pooling mean
  --text_layers -1,-2,-3,-4`, `--text_context 2` (ghép ngữ cảnh trước), hoặc fine-tune BERT ở mức utterance
  trước khi trích đặc trưng.
- **Wav2Vec2.** Cho bài toán cảm xúc, các tầng giữa và trên (ví dụ `--audio_layers 6,7,8,9` với bản base)
  thường tốt hơn tầng cuối. Mỗi utterance được encode riêng để group-norm của wav2vec2-base không bị ảnh hưởng
  bởi zero-padding.
- **CLIP.** Nên cắt mặt người nói trước khi đưa vào, đưa ảnh qua `frames_dir`. IEMOCAP có hai người trong cùng
  khung hình, nên cần crop đúng phía của người đang nói. MELD cần chọn đúng khuôn mặt của speaker.
- **mamba_ssm với d_state=512.** Một số phiên bản kernel CUDA không hỗ trợ d_state lớn như vậy. Nếu gặp lỗi,
  dùng `--ssm_backend torch` (chậm hơn nhưng chuỗi hội thoại ngắn, tối đa khoảng 110 utterance, nên vẫn chạy được).
- **MELD lr = 5e-6** (Table 2) rất nhỏ so với một mô hình khởi tạo ngẫu nhiên. Nếu loss giảm quá chậm, nên quét lr.
