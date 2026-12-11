# Data Dictionary — Logistics Intelligence System

**Prediction Point ($T_0$):** Pre-dispatch (`shipment_date`), when order, customer, origin hub, carrier, weight, distance, and promised SLA are known.  
**Data Source:** 7 synthetic relational CSV tables in `data/raw/`.

---

## 1. Table Overview & Grain

| Table | Rows | Grain (1 Row =) | Primary Key | Foreign Keys | Available at $T_0$? |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `customer.csv` | 35,000 | 1 customer | `customer_id` | — | Yes |
| `orders.csv` | 100,000 | 1 order | `order_id` | `customer_id` | Yes |
| `hubs.csv` | 15 | 1 origin hub | `hub_id` | — | Yes |
| `shipment.csv` | 100,000 | 1 shipment | `shipment_id` | `order_id`, `origin_hub_id`, `carrier_id` | Yes *(except `shipment_status`)* |
| `delivery_attempts.csv` | 123,327 | 1 delivery attempt | `attempt_id` | `shipment_id` | **No** *(post-dispatch leakage)* |
| `shipment_financials.csv` | 100,000 | 1 shipment financial record | `financial_id` | `shipment_id` | **No** *(post-outcome costs only)* |
| `shipment_outcomes.csv` | 100,000 | 1 shipment outcome | `outcome_id` | `shipment_id` | **No** *(targets & outcome timestamps)* |

---

## 2. Key Columns & Leakage Boundaries

- **`customer.csv`**: `customer_id`, `customer_type`, `customer_city`, `customer_state`, `region`, `city_tier`, `customer_since`, `preferred_payment_mode`, `customer_status`, `data_source`
- **`orders.csv`**: `order_id`, `customer_id`, `order_datetime`, `order_value`, `payment_mode`, `order_channel`, `product_category`, `item_count`, `order_priority`, `data_source`
- **`hubs.csv`**: `hub_id`, `hub_home`, `hub_city`, `hub_state`, `region`, `hubtype`, `daily_processecing_capacity`, `operational_hours`, `hub_status`, `data_source`
- **`shipment.csv`**: `shipment_id`, `order_id`, `shipment_date`, `origin_hub_id`, `destination_city`, `destination_state`, `carrier_id`, `package_weight_kg`, `distance_km`, `promised_sla_hours`, `shipping_service`, `shipment_status` *(exclude `shipment_status` at $T_0$)*
- **`delivery_attempts.csv`**: `attempt_id`, `shipment_id`, `attempt_number`, `attempt_datetime`, `attempt_status`, `failure_reason`, `ndr_raised`, `next_attempt_scheduled`, `delivery_agent_id`, `data_source` *(future leakage at $T_0$; only for future $T_2$ NDR scoring)*
- **`shipment_financials.csv`**: `financial_id`, `shipment_id`, `forward_shipping_cost`, `reverse_shipping_cost`, `packaging_cost`, `cod_collection_fees`, `shipping_revenue`, `sla_penalty_amount`, `other_operational_cost`, `currency`, `data_source` *(used only for Decision Engine ₹ cost matrix & ROI)*
- **`shipment_outcomes.csv`**: `outcome_id`, `shipment_id`, `final_status`, `is_rto`, `is_sla_breach`, `delivery_datetime`, `rto_datetime`, `actual_delivery_hours`, `sla_breach_hours`, `outcomes_recorded_at`, `data_source` *(targets: `is_sla_breach` on `Delivered`; `is_rto` on `Delivered + Returned`)*

---

## 3. Cohort & Label Policy Summary

- **Mature Cutoff:** `order_month <= 2026-11` (`2026-12` excluded from training due to ~46% open orders / right-censoring bias).
- **SLA Cohort (`92,753` mature rows):** `final_status == "Delivered"` (`Returned` always has `is_sla_breach = 0`).
- **RTO Cohort (`96,218` mature rows):** `final_status in ["Delivered", "Returned"]`.
- **Excluded (`Cancelled` + Open/In-Flight):** Never silently labeled as SLA/RTO success or failure; `open_cohort.csv` (`1,231` rows) reserved for live scoring demo.
