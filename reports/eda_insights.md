# Phase 3 — Exploratory Data Analysis (EDA) Insights

**Source Notebook:** `notebooks/01_eda_foundation.ipynb`  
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
   - **Feature Idea (Phase 4):** `remaining_sla_hrs = promised_sla_hours - order_to_ship_hrs` and `sla_consumed_ratio = order_to_ship_hrs / promised_sla_hours`.
3. **Hub & Package Signals:**
   - `hubtype`: `Regional` (`36.02%`) vs `Zonal` (`33.33%`) / `Sub-Regional` (`33.29%`).
   - Individual `origin_hub_id`: Top 4 breachers are all **Regional** (`HUB00011` Chennai `36.96%`, `HUB00006` Gurugram `36.89%`, `HUB00003` Ahmedabad `36.03%`, `HUB00002` Pune `35.77%`) vs **Zonal** (`HUB00010` Bengaluru `32.57%`, `HUB00001` Mumbai `32.79%`).
   - `package_weight_kg`: Lightest quartile (`32.66%`) -> heaviest quartile (`35.06%`).

### B. What Drives RTO (`is_rto`, Base = `3.61%`)
1. **`payment_mode` (Dominant Signal — ~4x Risk Jump):**
   - `COD`: **`6.55%`** (`37,887` orders)
   - `Prepaid`: `1.79%`, `Card`: `1.72%`, `UPI`: `1.68%`
   - **Feature Idea (Phase 4):** Binary `is_cod` flag.
2. **Customer History Signal:**
   - Customers with prior RTO show `4.08%` RTO vs `3.59%` without (`has_prior_rto`).
   - **Leakage Guardrail (Phase 4):** Must enforce `prior_rto_datetime < current_shipment_datetime` when computing historical RTO counts in `src/features/` (not simple row-order `cumsum()`).
3. **Weak / Flat / Confounded Static Signals:**
   - `city_tier`, `product_category`, `order_priority`, `customer_type`, `customer_status`, `order_channel`, `order_value`, `distance_km`, `package_weight_kg`, `order_to_ship_hrs` all sit narrowly around `3.37%–3.90%`.
   - `is_diff_city` (`customer_city != destination_city`) is **`0` for 100% of rows (`97,653`)** — drop (zero variance).
   - `pay_mismatch` (`payment_mode != preferred_payment_mode`) looked like `4.24%` (`0`) vs `2.56%` (`1`) overall, **but inside `COD`-only it is `6.52%` vs `6.69%`** — confirmed **Simpson's Paradox** driven by `COD` mix; drop or deprioritise.

### C. Financial Cost Matrix (`shipment_financials.csv`)
| Outcome Group | Total Cost (₹) | Shipping Revenue (₹) | Net Margin (₹) | Incremental Loss vs On-Time |
| :--- | :---: | :---: | :---: | :---: |
| **Delivered (On-Time)** | ₹251.94 | ₹41.30 | -₹210.64 | — |
| **Delivered (SLA Breach)** | ₹300.49 | ₹47.79 | -₹252.70 | **+₹42.06** *(₹44.66 SLA penalty + extra ops)* |
| **Returned (RTO)** | ₹436.93 | ₹0.00 | -₹436.93 | **+₹226.29** *(₹162.29 reverse shipping + ₹59.40 ops + lost rev)* |
| **Cancelled** | ₹268.19 | ₹0.00 | -₹268.19 | +₹57.55 |

- **Decision Engine Takeaway:** An RTO causes **~5.4x** more incremental net loss than an SLA breach (`₹226.29` vs `₹42.06`), directly guiding cost-sensitive threshold tuning in Phase 6.

---

## 4. Strict Leakage Prevention Guardrails ($T_0$ Cutoff)

Never include these post-dispatch / post-outcome columns in $T_0$ training features:
- `shipment.shipment_status`
- `shipment_outcomes.*` (`final_status`, `delivery_datetime`, `rto_datetime`, `actual_delivery_hours`, `sla_breach_hours`, `outcomes_recorded_at`)
- `delivery_attempts.*` (post-dispatch events; only for a future $T_2$ NDR model)
- `shipment_financials.*` (post-outcome costs/penalties; use **only** for Cost Matrix & ROI evaluation)

---

## 5. Phase 3 Exit & Next Milestones (Notion Section 13)

- [x] **EDA Completed:** Integrity gates, label policy, chronological cutoff (`<= 2026-11`), signal hunt, and financial cost matrix documented in `notebooks/01_eda_foundation.ipynb`.
- [ ] **Phase 1–2 Exit Gate (Next):** Create `docs/data_dictionary.md` & `docs/label_policy.md`, then implement modular ingestion/validation in `src/data/` with automated `pytest` quality gates before starting **Phase 4 (Feature Engineering)**.
