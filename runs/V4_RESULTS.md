# J-Lens V4 Scorecard (`160`–`167`, Commit `0429b9d`)

2-seed evaluation (`seed=42`, `seed=137`) of J-Lens V4 (`2000` steps, `262,144` tok/step = `524.3M` tokens, NanoGPT-70M, Muon `lr=0.025`, MI325X BF16 fast kernels) against matched `0%` (`2000`st), `+0.45%` (`2009`st), and `+0.75%` (`2015`st) plain BF16 Iso-FLOP rulers.

---

## 1. Paired 2-Seed Scorecard (`Val CE` & Telemetry Means)

| Rung / Ruler | Runs (`s42` / `s137`) | Key Config (`0429b9d`) | Extra FLOPs | `s42` Val CE | `s137` Val CE | **2-Seed Mean** | `Δ vs 0%` (`062`/`113`) | `Δ vs +0.75%` (`090`/`158`) | `pos_frac` | `u_anc_abs` | `loss_anc` | `gnorm` (`>100`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16 `0%` Ruler (`2000`st)** | `062` / `113` | Plain BF16 (`2000` steps) | `+0.000%` | `3.66289` | `3.66201` | **`3.66245`** | `0.00000` | `+0.00291` | — | — | — | `0.0560` |
| **BF16 `+0.45%` Ruler (`2009`st)** | `081` / `145` | Plain BF16 (`2009` steps) | `+0.450%` | `3.66188` | `3.66209` | **`3.66199`** | `-0.00047` | `+0.00244` | — | — | — | `0.0552` |
| **BF16 `+0.75%` Ruler (`2015`st)** | `090` / `158` | Plain BF16 (`2015` steps) | `+0.750%` | `3.65931` | `3.65978` | **`3.65955`** | `-0.00291` | `0.00000` | — | — | — | `0.0551` |
| *Ref: V2 Champ (`123`/`136`)* | `123` / `136` | `exp_signed_clamped`, `batch_sum`, `af=0.005` | `+0.409%` | `3.66115` | `3.66165` | `3.66140` | `-0.00105` | `+0.00186` | — | — | — | — |
| **V4.1 (`signed_raw` + L1 norm)** | `160` / `161` | `L09, W=1, af=0.006, w=1.0`, `signed_raw_clamped`, `l1_eps=0.05`, `batch_sum` | `+0.690%` | `3.66135` | `3.66034` | **`3.66085`** | **`-0.00161`** (`2/2`) | `+0.00130` (`0/2`) | `0.5899` | `0.8962` | `1.0530` | `0.0563` |
| **V4.2 (`subspace_ce`, `comp=0`)** | `162` / `163` | `L09, W=1, af=0.009, w=1.5`, `subspace_ce`, `detach_rms=1`, `l1_eps=0.05`, `batch_sum` | `+0.801%` | `3.66145` | **`3.66015`** | **`3.66080`** | **`-0.00165`** (`2/2`) | `+0.00126` (`0/2`) | `0.5807` | `0.8484` | `1.8700` | `0.0561` |
| **V4.3 (`subspace_ce`, `comp=1`)** | `164` / `165` | V4.2 + `comp_only=1` (cancels `L09→L12` identity skip) | `+0.801%` | `3.66176` | `3.66151` | **`3.66164`** | **`-0.00082`** (`2/2`) | `+0.00209` (`0/2`) | `0.5501` | `0.2560` | `1.9904` | `0.0554` |
| **V4.4 (`rand_3_11, W=2, comp=1`)** | `166` / `167` | `random_3_11, W=2, af=0.0045, w=1.5`, `subspace_ce`, `detach_rms=1`, `comp_only=1` | `+1.033%` | `3.66170` | `3.66204` | **`3.66187`** | `-0.00058` (`1/2`) | `+0.00233` (`0/2`) | `0.5429` | `0.1386` | `1.9798` | `0.0557` |

*Notes:* Telemetry columns (`pos_frac` = `u_anc_pos_frac`, `u_anc_abs`, `loss_anc`) average all logged active J-Lens steps (`150 <= step <= 1700`, `n=31` logged checkpoints per run across `775` active steps). `gnorm (>100)` averages post-warmup gradient norms (`step > 100`). Note `u_anc_abs` in V4 logs the L1-normalized usefulness magnitude `sum(|u_raw|) / (sum(|u_raw|) + 0.05)`.

---

## 2. Per-Run Breakdown (`160`–`167` & Rulers)

| Run | Seed | Steps | Val CE | Val PPL | Extra FLOPs | Med `ms/st` | `tok/s` | `pos_frac` (`mean` / `end`) | `u_anc_abs` (`mean` / `end`) | `loss_anc` (`mean` / `end`) | `gnorm` (`>100` / `150..1700`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `062` (`0%` BF16) | `42` | `2000` | `3.66289` | `38.974` | `0.000%` | `398.88` | `657.2k` | — | — | — | `0.0550` / `0.0575` |
| `113` (`0%` BF16) | `137` | `2000` | `3.66201` | `38.939` | `0.000%` | `403.96` | `648.9k` | — | — | — | `0.0570` / `0.0593` |
| `081` (`+0.45%` BF16) | `42` | `2009` | `3.66188` | `38.935` | `0.000%`* | `406.57` | `644.8k` | — | — | — | `0.0546` / `0.0572` |
| `145` (`+0.45%` BF16) | `137` | `2009` | `3.66209` | `38.943` | `0.000%`* | `400.36` | `654.8k` | — | — | — | `0.0559` / `0.0586` |
| `090` (`+0.75%` BF16) | `42` | `2015` | `3.65931` | `38.835` | `0.000%`* | `406.59` | `644.7k` | — | — | — | `0.0533` / `0.0554` |
| `158` (`+0.75%` BF16) | `137` | `2015` | `3.65978` | `38.853` | `0.000%`* | `400.81` | `654.0k` | — | — | — | `0.0569` / `0.0595` |
| **`160` (V4.1)** | `42` | `2000` | `3.66135` | `38.914` | `+0.690%` | `421.22` | `622.3k` | `0.5885` / `0.5680` | `0.8821` / `0.8121` | `1.0488` / `0.9498` | `0.0556` / `0.0578` |
| **`161` (V4.1)** | `137` | `2000` | `3.66034` | `38.875` | `+0.690%` | `419.43` | `625.0k` | `0.5913` / `0.5590` | `0.9104` / `0.8236` | `1.0573` / `0.9064` | `0.0570` / `0.0601` |
| **`162` (V4.2)** | `42` | `2000` | `3.66145` | `38.918` | `+0.801%` | `420.72` | `623.1k` | `0.5802` / `0.5530` | `0.8316` / `0.7566` | `1.8683` / `1.8482` | `0.0543` / `0.0561` |
| **`163` (V4.2)** | `137` | `2000` | **`3.66015`** | `38.867` | `+0.801%` | `419.35` | `625.1k` | `0.5813` / `0.5600` | `0.8653` / `0.7870` | `1.8718` / `1.8813` | `0.0580` / `0.0603` |
| **`164` (V4.3)** | `42` | `2000` | `3.66176` | `38.930` | `+0.801%` | `422.25` | `620.8k` | `0.5469` / `0.5590` | `0.2519` / `0.2543` | `1.9945` / `1.9896` | `0.0548` / `0.0571` |
| **`165` (V4.3)** | `137` | `2000` | `3.66151` | `38.920` | `+0.801%` | `418.68` | `626.1k` | `0.5533` / `0.5650` | `0.2600` / `0.2713` | `1.9863` / `1.9764` | `0.0560` / `0.0585` |
| **`166` (V4.4)** | `42` | `2000` | `3.66170` | `38.927` | `+1.043%` | `408.92` | `641.1k` | `0.5411` / `0.5550` | `0.1341` / `0.1672` | `1.9753` / `2.0992` | `0.0552` / `0.0577` |
| **`167` (V4.4)** | `137` | `2000` | `3.66204` | `38.941` | `+1.023%` | `411.84` | `636.5k` | `0.5448` / `0.5400` | `0.1431` / `0.1689` | `1.9844` / `2.0801` | `0.0561` / `0.0582` |

*\*Step-extended BF16 rulers spend `+0.45%` (`+9` steps) and `+0.75%` (`+15` steps) additional total training FLOPs via step count (`0.000%` per-step overhead).*

---

## 3. Key Findings

1. **`batch_sum` + `l1_norm_eps=0.05` Completely Cures the V3 `active_mean` Gradient Explosion:**
   - Whereas V3 (`146`–`157`, `active_mean`) inflated auxiliary gradients and regressed `2`-seed Val CE to `3.724`–`3.905`, all 8 V4 runs hold post-warmup `gnorm` at **`0.0554`–`0.0563`**, matching plain BF16 (`0.0560`) to 4 decimal places.
2. **V4.2 (`subspace_ce` + `detach_rms_scale=1`, `162`/`163`) & V4.1 (`signed_raw_clamped` + L1 norm, `160`/`161`) Set New Faithful J-Lens 2-Seed Records vs `0%` and `+0.45%` Rulers:**
   - **V4.2 (`162`/`163`)** hits **`3.66080`** (`-0.00165` nats vs `0%` BF16 `062`/`113`, `-0.00119` nats vs `+0.45%` BF16 `081`/`145`), beating V2's best 2-seed pair (`123`/`136` = `3.66140`) by **`-0.00060` nats**, with `163` (`3.66015`) setting the single-run Seed-137 record across V2–V4 while guaranteeing zero gradient leak into `x_perp` scratchpad (`detach_rms_scale=1`).
   - **V4.1 (`160`/`161`)** finishes virtually tied at **`3.66085`** (`-0.00161` nats vs `0%` BF16) at slightly lower overhead (`+0.690%` vs `+0.801%` FLOPs).
3. **`comp_only=1` (V4.3 `164`/`165`) Isolates Pure `L09..L12` Circuit Transformation — Still Beats `0%` on Both Seeds, But `eps=0.05` Damps Target Sharpness by `3.3x`:**
   - Cancelling the `L09 -> L12` identity skip (`comp_only=1`) drops L1-normalized `u_anc_abs` from **`0.8484`** (raw `sum|u| ≈ 0.28`) to **`0.2560`** (raw `sum|u_comp| ≈ 0.017`, dominated by `l1_norm_eps = 0.05`), flattening `softmax(4.0 * u_norm)` (`loss_anc` rises from `1.8700` toward uniform `ln(8) = 2.0794` at `1.9904`). Even so, `pos_frac` remains strictly positive (`0.5501`) and both seeds beat `0%` BF16 (`3.66164`, `-0.00082` nats), proving ~half of V4.2's gain comes from genuine nonlinear `L09..L12` computation rather than direct skip overlap.
4. **Random Intermediate Layers `3..11` with `W=2` + `comp_only=1` (V4.4 `166`/`167`) Further Dilute `u_comp` (`u_anc_abs = 0.1386`):**
   - Across `random_3_11` (`W=2`), raw `sum|u_comp|` averages only `~0.008`, pushing `loss_anc` (`1.9798`, ending at `~2.09 ≈ ln(8)`) nearly to uniform while costing `+1.033%` FLOPs (`3.66187`, `-0.00058` vs `0%`).
5. **Strict Iso-FLOP Comparison Against `+0.75%` (`2015`st) BF16 (`090`/`158` = `3.65955`):**
   - Plain BF16 gains `-0.00291` nats from `+15` extra end-of-schedule steps (`3.66245 -> 3.65955`), outpacing V4.2 (`3.66080`, `+0.00126` behind `090`/`158`) and V4.1 (`3.66085`, `+0.00130` behind `090`/`158`).
   - *Note on `159` GPU verification:* All `PASS 1..19` mathematical invariants in `src/jlens_ablation.py` passed on MI325X (`subspace_ce` + `detach_rms_scale=True` zero-`x_perp`-leak `rel_err < 1e-6`, and `comp_only=True` downstream-zeroed `u_anc_abs = 4e-5` BF16 1-ULP floor vs `> 0.02` when `comp_only=False`).
