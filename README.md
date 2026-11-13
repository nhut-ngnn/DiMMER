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
  U_m  = Conv1D_m(LN(x_m))                               (Eq.1)  d_m → d=1024, LN đầu vào: xem bên dưới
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
| MCAF có residual không | **Có** (Eq.14 không có, xem "Sửa lỗi sụp lớp") | `mcaf_residual=False` hoặc `--paper_arch` |
| Chuẩn hoá đặc trưng đầu vào | **LayerNorm** trước Conv1D của Eq.1 | `input_norm=False` hoặc `--paper_arch` |
| Khởi tạo speaker embedding | N(0, 0.02²) (mặc định của PyTorch là N(0,1)) | `spk_init_std` hoặc `--paper_arch` |
| Classifier "FC + GELU + Softmax" | Linear-GELU-Dropout-Linear | |
| Hướng KL | Đúng Eq.21: KL(P_student ‖ P_teacher) | `--kl_direction kd` |
| Gradient có đi qua teacher không | Không (detach, theo chuẩn mutual learning) | `--no_detach_teacher` |
| Nhân τ² | Không | `tau_sq=True` |
| LR scheduler | none | `--scheduler cosine/step` |
| Số epoch | Tối đa 50 (theo trục x của Fig. 2), dừng sớm khi valid WF1 không tăng sau 10 epoch | `--epochs`, `--patience` (0 = tắt) |
| Validation cho IEMOCAP | LOSO: session 5 chỉ dùng để test (31 hội thoại). Session 1-4 chia train / valid: 10% hội thoại (ngẫu nhiên theo seed) làm valid để chọn epoch | `--loso_session N` cho fold khác, `--valid_ratio --seed`; `--loso_session 0` dùng split train/valid/test lưu trong đặc trưng |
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
python scripts/train.py --data feats/iemocap.pkl --dataset iemocap --epochs 50   # LOSO: train/valid S1-4, test S5
python scripts/train.py --data feats/meld.pkl    --dataset meld    --epochs 50
# GPU dùng chung, bị OOM / CUDNN_STATUS_INTERNAL_ERROR: thêm --grad_ckpt (peak ~4 GB thay vì >8.5 GB)
```

Dùng trực tiếp trong code:

```python
from bissm_cl import BiSSMCL, BiSSMCLConfig, bissm_cl_loss, MultiOptimizer
model = BiSSMCL(BiSSMCLConfig(n_classes=6, n_speakers=2))
logits = model({'t': T, 'a': A, 'v': V}, speakers, mask)          # dict t/a/v/x -> (B, L, C)
loss, parts = bissm_cl_loss(logits, labels, mask, tau=1.0)
```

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

| IEMOCAP, 30 epoch, seed 0, batch 16, `--loso_session 0` | Valid WF1 tốt nhất | Test acc / WF1 tại epoch đó |
|---|---|---|
| `--paper_arch` | 53.1 | 42.1 / 36.7 (đoán 1 lớp suốt 10 epoch đầu) |
| Mặc định (cả hai sửa đổi) | 63.4 | 59.5 / 58.0 (đủ 6 lớp từ epoch 2) |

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
