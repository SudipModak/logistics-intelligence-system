# Phase 5 — Exploratory Data Analysis (EDA) Insights

**Source Notebook:** `notebooks/01_eda_foundation.ipynb` (Cells 1–16)  
**Scope:** 7 relational CSV tables in `data/raw/` (`100,000` orders/shipments, `35,000` customers, `15` hubs, `123,327` delivery attempts)

---

## 1. Data Quality & Integrity Gates (All Passed)

| Check | Result | Details |
| :--- | :--- | :--- |
| **Primary Keys** | PASS (`0` duplicates) | `customer` (35k), `orders` (100k), `hubs` (15), `shipment` (100k), `attempts` (123,327), `financials` (100k), `outcomes` (100k) |
| **Foreign Keys** | PASS (`0` orphans) | All 6 FK edges resolve 100% cleanly |
| **Time-Travel Sanity** | PASS (`0` violations) | `0` negative `order -> ship` or `ship -> delivery` durations |
| **Structural Nulls** | PASS (100% consistent) | `outcomes` has `5,875` nulls in delivery fields = exact sum of non-Delivered statuses (`1,116 + 779 + 120 + 332 + 3,528`); `rto_datetime` has `96,472` nulls (`100,000 - 3,528 Returned`) |
| **Date Range** | `2025-01-01` to `2026-12-08` (Orders) | Shipments span `2025-01-01` to `2026-12-10` |
| **Dispatch Lead Time** | `2.00` to `47.98` hrs | `order_to_ship_hrs` mean = `23.85` hrs, median = `22.40` hrs |

---

## 2. Target & Cohort Definitions (Label Policy)

### Outcome Breakdown (`100,000` Shipments)
- **Delivered (On-Time):** `62,271` (`62.27%`)
- **Delivered (SLA Breach):** `31,854` (`31.85%`)
- **Returned (RTO):** `3,528` (`3.53%`) — *Note: all `Returned` rows have `is_sla_breach = 0`*
- **Cancelled:** `1,116` (`1.12%`) — `mean = 0.34` attempts (`median = 0`, `max = 1`)
- **Open / In-Flight (`1,231` rows, `1.23%`):** `In_Transit` (`779`) + `Pending Dispatch` (`332`) + `Out for Delivery` (`120`)

### Modeling Cohort Decisions
1. **RTO Risk Model:** Train/evaluate on `Delivered + Returned` (**`97,653`** rows; base RTO rate = **`3.61%`** — class imbalance).
2. **SLA Breach Model:** Train/evaluate on `Delivered` only (**`94,125`** rows; base SLA breach rate = **`33.84%`**). Excluding `Returned` prevents the SLA model from treating RTO orders as "on-time deliveries".
3. **Exclude `Cancelled` (`1,116`) & Open/In-Flight (`1,231`):** Open orders have immature labels; `2026-12` alone has `1,227` open orders out of `2,676` (`~45.9%`), causing right-censoring bias (`4.39%` apparent RTO spike in Dec vs `3.30%–3.92%` in Jan–Nov).
4. **Chronological Split Principle:** Use mature history up to `2026-11` (`8,625 / 8,629` closed) for Train/Validation/Test, and reserve `2026-12` open shipments for live dashboard scoring tests.

---

## 3. Domain Signal Findings

### A. What Drives SLA Breach (`is_sla_breach`, Base = `33.84%`)
1. **`carrier_id` (Strongest Categorical Signal — ~16% Spread):**
   - High-risk carriers: `CAR0008` (**`41.59%`**), `CAR0001` (**`40.40%`**)
   - Mid-tier: `CAR0002` (`34.59%`), `CAR0003` (`32.19%`), `CAR0004` (`32.07%`)
   - Low-risk carriers: `CAR0005` (**`25.41%`**), `CAR0007` (**`25.76%`**), `CAR0006` (**`25.98%`**)
2. **Promise Pressure Paradox (`shipping_service`, `promised_sla_hours`, `distance_km`):**
   - `Express` breaches more (**`43.02%`**) than `Standard` (**`31.61%`**).
   - Tight SLA `(24–48 hrs)` breaches **`41.76%`** vs relaxed `(120–156 hrs)` **`23.30%`**.
   - Short distance `(12–28.9 km)` breaches **`41.56%`** vs long distance `(1,465.8–2,795.4 km)` **`24.49%`**.
   - **Root Cause:** Short/Express shipments have tight SLAs (`24–48h`), while warehouse dispatch (`order_to_ship_hrs`, mean `23.85h`) consumes most of the promised window before transit even starts.
   - **Feature Idea (Phase 6):** `remaining_sla_hrs = promised_sla_hours - order_to_ship_hrs` and `sla_consumed_ratio = order_to_ship_hrs / promised_sla_hours`.
3. **Moderate Signals:**
   - `hubtype`: `Regional` (`36.02%`) vs `Zonal` (`33.33%`) / `Sub-Regional` (`33.29%`).
   - `package_weight_kg`: Lightest quartile (`32.66%`) -> heaviest quartile (`35.06%`).

### B. What Drives RTO (`is_rto`, Base = `3.61%`)
1. **`payment_mode` (Dominant Signal — ~4x Risk Jump):**
   - `COD`: **`6.55%`** (`37,887` orders)
   - `Prepaid`: `1.79%`, `Card`: `1.72%`, `UPI`: `1.68%`
   - **Feature Idea (Phase 6):** Binary `is_cod` flag.
2. **Weak / Flat Static Signals:**
   - `city_tier`, `product_category`, `order_priority`, `customer_type`, `customer_status`, `order_channel`, `order_value`, `distance_km`, `package_weight_kg`, `order_to_ship_hrs` all sit narrowly around `3.37%–3.90%`.
   - `is_diff_city` (`customer_city != destination_city`) is **`0` for 100% of rows (`97,653`)** — drop (zero variance).
   - `pay_mismatch` (`payment_mode != preferred_payment_mode`) shows `4.24%` (`0`) vs `2.56%` (`1`), likely confounded by `COD` share; verify inside `COD`-only slice.

---

## 4. Strict Leakage Prevention Guardrails ($T_0$ Cutoff)

Never include these post-dispatch / post-outcome columns in $T_0$ training features:
- `shipment.shipment_status`
- `shipment_outcomes.*` (`final_status`, `delivery_datetime`, `rto_datetime`, `actual_delivery_hours`, `sla_breach_hours`, `outcomes_recorded_at`)
- `delivery_attempts.*` (post-dispatch events; only for a future $T_2$ NDR model)
- `shipment_financials.*` (post-outcome costs/penalties; use **only** for Cost Matrix & ROI evaluation)

---

## 5. Remaining EDA Checks (Next Steps)

1. **Cell 17 — Customer History & Hub Load Check:** Check whether repeat customers with prior RTOs / high order frequency or specific `origin_hub_id`s carry strong RTO/SLA signal (using past-only point-in-time logic).
2. **Cell 18 — Financial Cost Matrix (`shipment_financials.csv`):** Compute exact average ₹ loss per RTO and per SLA Breach for threshold tuning and ROI estimation.
3. **Dataset Contract Gate (Notion Section 13):** Lock `docs/data_dictionary.md` and `docs/label_policy.md` before moving to Phase 6 Feature Engineering.
