# stimforge-lab

Lab exact (Fraction, thư viện chuẩn thuần) về hai cơ chế của **phân nhánh
theo điểm chững coverage + credit chuẩn hoá theo cây** trong huấn luyện RL
vòng kín mô phỏng: một lượt closure là chuỗi tinh chỉnh testbench trên
`M = 6` bin coverage, mỗi tinh chỉnh là cặp mặt nạ `(keep, add)` biến trạng
thái thành `(state & keep) | add` — có thể tăng coverage, chững (không
tăng), churn (mất bin này được bin khác) hoặc vỡ luồng (coverage sụp về
0). Hành động rút i.i.d. với trọng số hữu tỉ nên mọi phân phối đều liệt kê
exact bằng DP, không lấy mẫu.

> **English summary.** Exact-arithmetic toy inspired only by the abstract
> of arXiv:2612.40530 (StimForge). At an equal simulation budget
> (B=12, run length 4, 6 coverage bins), branching from the first
> coverage-stall state beats independent runs (E[best coverage] 4.702 vs
> 4.364, P(full coverage) 0.218 vs 0.117) and random branching
> (4.407 / 0.141), while using *fewer* sims than budget (11.44/12) because
> leftover sims cannot buy a whole branch. Lowest-coverage branching is
> worse than independent in every alphabet regime tested, and random
> branching at B=66 falls below independent — committing the whole budget
> to one shared prefix is a trap unless the branch point is chosen by the
> stall signal. Stall branching also loses for very short runs (L=2).
> On credit: with two subtrees, per-run and tree-normalised credit never
> disagree in sign (full binary census), but with three unbalanced
> subtrees they flip in 56/512 assignments for shape (4,4,1); the pooled
> per-run mean is biased by exactly `(n1-n2)(v1-v2)/(2(n1+n2))` relative
> to the tree mean, so branching multiplicity — which stall-guided
> branching deliberately makes unequal — leaks into per-run credit.
> Standard library only.

## Nguồn cảm hứng và giới hạn

Chỉ đọc abstract của arXiv:2612.40530, "StimForge: Branched
Simulator-in-the-Loop Reinforcement Learning for Coverage Closure"
(Abdollahi, Ashrafi, Kamal, Pedram; nộp 24/12/2026): coverage closure
trong kiểm chứng phần cứng tốn nhiều công viết/chỉnh stimulus; RL chuẩn
lấy các lượt closure độc lập nên ngân sách mô phỏng chia đều và mỗi
testbench chỉ được ghi nhận theo kết quả cuối của lượt chứa nó; StimForge
đọc báo cáo coverage, phân nhánh lượt closure tại iteration coverage bị
chững, và chuẩn hoá reward trên toàn cây phân nhánh để testbench dùng
chung nhận credit từ mọi lượt đi qua nó; model-agnostic, tối đa 66 mô
phỏng/thiết kế huấn luyện, chi phí suy luận không đổi; trên 8 mô hình mở
tới 30B, Pass@1 tăng 3,3–10,4 điểm, Cov@1 trung bình +5,4; cùng ngân
sách, phân nhánh theo điểm chững 76,4% Pass@1 so với 71,6% độc lập và
73,3–74,5% ngẫu nhiên/token-entropy/coverage thấp nhất; credit theo cây
hơn credit theo lượt 4,1 điểm, hai thành phần bổ trợ nhau.

Lab này **không** tái lập mô hình, benchmark hay số đo của bài gốc. Nó tự
hình thức hoá phần kiểm chứng được toàn bộ bằng số học exact: phân phối
coverage/điểm chững của một lượt, so sánh các luật chọn điểm phân nhánh ở
cùng ngân sách mô phỏng (độc lập, root, last, stall, stall-or-root,
lowest-coverage, entropy, random), quét ngân sách/độ dài lượt/chế độ bảng
chữ cái hành động, và census credit theo lượt so với credit theo cây.

## Phát hiện chính (benchmark 12 bảng, ~6,5 giây; 18 test)

1. **Một lượt closure chững gần như chắc chắn**: `E[coverage] = 212769/65536
   ≈ 3,247/6`, `P(full) = 333/8192 ≈ 4,1%`, nhưng `P(>=1 lần chững) =
   7499/8192 ≈ 91,5%`, `E[số lần chững] ≈ 1,454`, `P(vỡ luồng) ≈ 16,3%`.
   Điểm chững đầu tiên rải đều theo độ sâu (0: 18,8%, 1: 28,1%, 2: 27,6%,
   3: 17,1%) và coverage tại đó trải từ 0 tới 6.
2. **Chững chủ yếu là bão hoà, không phải kẹt thấp**: xác suất chững bước
   tiếp theo tăng đơn điệu theo coverage hiện tại — trung bình trên mọi
   trạng thái: cov 0: 3/16, 1: 1/4, 2: 7/20, 3: 77/160, 4: 51/80,
   5: 13/16, 6: 1. Tín hiệu chững vì thế chọn điểm mà tiền tố đã tốt để
   phân nhánh, không phải điểm tệ nhất.
3. **Phân nhánh theo điểm chững thắng ở cùng ngân sách** (B=12, L=4):
   E[best] stall 4,702 > random 4,407 > entropy 4,394 > độc lập 4,364 >
   lowest 4,180; P(full) stall 0,218 > random 0,141 > độc lập 0,117 >
   lowest 0,106. Stall thắng trong khi chỉ dùng trung bình 183/16 =
   11,44/12 mô phỏng — phần dư không đủ mua một nhánh nguyên.
4. **Lowest-coverage là cái bẫy**: bao gồm root thì luật này luôn chọn
   root (coverage 0, sụp thành lượt độc lập); loại root thì nó phân nhánh
   từ trạng thái vỡ/thấp (90,2% ở độ sâu 1) và thua độc lập ở cả 6 chế
   độ bảng chữ cái (mặc định, không vỡ, vỡ nhiều, không noop, noop nhiều,
   không churn). Entropy cũng phí ngân sách (dùng 10,57/12) và chỉ hơn
   độc lập chút ít.
5. **Ngân sách lớn không cứu phân nhánh ngẫu nhiên**: B=66 (trần của bài
   gốc), stall 5,536/0,573 > độc lập 5,420/0,485 > random 5,193/0,422 —
   random cam kết toàn bộ ngân sách vào một tiền tố chung duy nhất. Stall
   thắng độc lập ở mọi B ∈ {8, 12, 16, 24, 66} và mọi chế độ bảng chữ cái.
6. **Nhưng lượt quá ngắn thì stall thua**: B=24, L=2 stall 3,562 < độc lập
   3,718 (nhánh quá nông); L=3..8 stall thắng, khoảng cách P(full) lớn
   nhất quanh L=4–6 (0,357 vs 0,220 ở L=4; 0,574 vs 0,439 ở L=6).
7. **Tái dùng tiền tố là nguồn tiết kiệm**: k lá độ sâu 6 tốn
   `s + k(6-s)` mô phỏng khi phân nhánh ở độ sâu s, so với `6k` độc lập —
   s=3, k=8: 27 so với 48; s=5: 13. Phân nhánh càng sâu càng rẻ, nhưng
   hậu tố càng ngắn càng ít cơ hội sửa lỗ coverage.
8. **Lỗ coverage không đều**: sau một lượt, P(bin chưa phủ) từ 0,379
   (bin 1, 3 — được hành động churn cộng lại) tới 0,534 (bin 5). Cấu trúc
   bảng chữ cái tinh chỉnh quyết định lỗ nào cứng đầu, không chỉ số bin.
9. **Credit theo lượt vs theo cây: hai cây con không bao giờ lật dấu,
   ba cây con thì có**: census nhị phân đầy đủ — mọi hình (n1, n2) đều 0
   lần bất đồng dấu; hình (4,4,1) lật dấu 56/512 và 60/512 bất đồng
   0/khác-0; (3,2,1) có 18 bất đồng 0/khác-0 phía per-run. Credit per-run
   của tiền tố dùng chung tỉ lệ với số lượt đi qua nó (hai lá +1/3 mỗi lá
   cộng thành 2/3, so với credit cây 1/2 cho cả cây con).
10. **Độ chệch có công thức đóng**: trung bình gộp per-run chệch khỏi
    trung bình cây đúng `(n1-n2)(v1-v2)/(2(n1+n2))` — n=(8,1), v=(1,0)
    chệch 7/18. Phân nhánh theo điểm chững cố ý làm số lá các cây con
    không đều, nên nếu không chuẩn hoá theo cây, chính cơ chế phân nhánh
    rò vào credit: hai thành phần bổ trợ nhau có lý do cơ học, không chỉ
    thực nghiệm.

## Cách chạy

```bash
python3 -m unittest discover -s tests -v   # 18 test, ~17 giây
python3 benchmarks/bench.py                # 12 bảng, ~6,5 giây
```

API chính trong `stimforge_lab`: `default_alphabet` /
`alphabet_variants`, `apply_action`, `run_paths`, `final_distribution` /
`coverage_distribution`, `stall_steps` / `first_stall_depth` /
`branch_depth`, `strategy_outcomes` (luật root/last/stall/stall_or_root/
lowest/entropy/random) / `independent_outcomes`, `tree_sims`,
`per_run_credit` / `tree_credit` / `credit_sign_flips`,
`estimator_bias`, `stall_probability`, `hole_probability`.

## Hướng mở (v0.2)

- Đọc toàn văn đối chiếu định nghĩa advantage chuẩn hoá theo cây và luật
  chọn điểm chững gốc (chững = coverage phẳng hay gồm cả vỡ luồng).
- Cập nhật policy một bước exact: softmax/linear policy, đo tương tác
  phân nhánh × credit trên kỳ vọng coverage sau cập nhật.
- Nhiều lượt gốc + phân nhánh thích ứng theo ngân sách còn lại (không
  lãng phí phần dư), phân nhánh đệ quy nhiều tầng.
- Bảng chữ cái phụ thuộc trạng thái kiểu policy học được: xác suất hành
  động đổi theo coverage hiện tại, census chế độ stall còn thắng.
- Bin coverage có trọng số/khó không đều và mục tiêu coverage < 100%.
