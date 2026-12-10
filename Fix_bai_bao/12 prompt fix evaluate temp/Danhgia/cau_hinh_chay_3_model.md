# Bảng tổng hợp cấu hình chạy API của Claude, DeepSeek và ChatGPT

Nguồn dữ liệu kiểm chứng trực tiếp từ 3 file hợp nhất:
- `Claude`: `Danhgia/claude-haku-5.5/output/claude_merged.json` (`model: claude-haiku-5-5`)
- `DeepSeek`: `Danhgia/deepseek-flash/ouput/deepseek_merged.json` (`model: deepseek/deepseek-v4.1-flash`)
- `ChatGPT`: `Danhgia/gpt-luna-6/output/chatgpt_merged.json` (`model: openai/gpt-6-luna`)

*(Mỗi ô prompt có `n = 500` bản tóm tắt, toàn bộ `finish_reason = "stop"` = 500/500.)*

---

## 1. Bảng tóm tắt theo nhóm cấu hình chạy

| Model | Nhóm Prompt | Ngày chạy (UTC) | Provider / Định tuyến | `max_tokens` | `temperature` | Cấu hình Thinking / Reasoning | `avg_out` (tokens) | `rt > 0` (`avg_rt`) | Tổng chi phí (USD) |
|---|---|---|---|---:|---|---|---:|---|---:|
| **Claude** (`claude-haiku-5-5`) | `Baseline, P1_CoD, P2_FactCore, P3_LostInMiddle` | 2026-11-24 *(13 mẫu patch 2026-11-28)* | `anthropic` (Standard API) | `16384` | `omitted` | Không truyền cờ `thinking` tường minh | `607.9 – 3,270.8` | `N/A` *(API không tách `rt`)* | `N/A` |
| **Claude** (`claude-haiku-5-5`) | `S1, S2, O1, O2, L50, L150` | 2026-11-24 | `anthropic_batch` | `32768` | `omitted` | `thinking = "default_adaptive"` | `3,675.9 – 10,097.6` | `N/A` *(API không tách `rt`)* | `~$6.09` *(batch est: `$5.5758` + `$0.5125`)* |
| **Claude** (`claude-haiku-5-5`) | `D50, D100` | 2026-11-26 | `anthropic_batch` | `32768` | `omitted` | `thinking = "adaptive"`, `effort = "low"` | `7,756.9 – 10,657.7` | `N/A` *(API không tách `rt`)* | `$2.4323` *(batch est)* |
| **DeepSeek** (`deepseek/deepseek-v4.1-flash`) | `Baseline, P1_CoD, P2_FactCore, P3_LostInMiddle` | 2026-11-25 *(352 mẫu Baseline patch 2026-11-27)* | `openrouter` (`deepinfra/fp8/flex, DeepInfra, CoreWeave, Novita`) | `16384` | `0.0` | `reasoning = {"enabled": true}` | `1,644.0 – 4,768.0` | `500/500` (`1,039.0 – 4,507.9`) | `$2.8960` |
| **DeepSeek** (`deepseek/deepseek-v4.1-flash`) | `D50, D100` | 2026-11-27 | `openrouter` (`DeepInfra` 500/500) | `16384` | `0.0` | `reasoning = {"effort": "low"}` | `7,071.2 – 8,194.1` | `500/500` (`6,775.2 – 7,874.4`) | `$2.7007` |
| **DeepSeek** (`deepseek/deepseek-v4.1-flash`) | `S1, S2, O1, O2` | **2026-12-08** | `openrouter` (`DeepInfra` 500/500) | `16384` | `0.0` | `reasoning = {"effort": "low"}` | `6,388.5 – 6,782.7` | `500/500` (`6,114.1 – 6,502.9`) | `$4.6579` |
| **DeepSeek** (`deepseek/deepseek-v4.1-flash`) | `L50, L150` | 2026-10-10..11 | `deepseek` *(đợt cũ)* | `4096` | `unlogged` (`stream=true`) | `reasoning = {"enabled": false}` | `103.0 – 386.3` | `0/500` (`0.0`) | `$0.1625` |
| **ChatGPT** (`openai/gpt-6-luna`) | `Baseline, P1_CoD, P2_FactCore, P3_LostInMiddle` | 2026-11-27 | `openrouter` | `16384` | `0.0` *(guid 363 P2 ở `0.1`)* | `default_model_reasoning` | `238.0 – 343.2` | `376–490 / 500` (`35.9 – 183.3`) | `$0.5831` |
| **ChatGPT** (`openai/gpt-6-luna`) | `D50, D100` | 2026-11-27 | `openrouter` (`OpenAI` 500/500) | `16384` | `0.0` | `reasoning = {"effort": "low"}` | `1,031.8 – 1,050.2` | `500/500` (`829.8 – 831.4`) | `$0.6896` |
| **ChatGPT** (`openai/gpt-6-luna`) | `S1, S2, O1, O2, L50, L150` | 2026-10-10..11 | `openai` (chủ yếu) + `openrouter` (mẫu cuối/patch) | `unlogged` / `4096` / `16384` | `unlogged` | `default_model_reasoning` | `289.0 – 3,427.0` | `500/500` (`91.5 – 3,229.0`) | `N/A` *(chỉ bản ghi OpenRouter có `cost`)* |

---

## 2. Bảng chi tiết từng prompt × từng model (36 cấu hình)

| Model | Prompt | Ngày chạy (UTC) | Provider | `max_tokens` | `temperature` | Thinking / Reasoning | `avg_in` | `avg_out` | `avg_rt` (`rt>0`) | Chi phí (USD) | Ghi chú |
|---|---|---|---|---:|---|---|---:|---:|---:|---:|---|
| Claude | `Baseline` | 2026-11-24 / 11-28 | `anthropic` | `16384` | `omitted` | `standard_api (no flag)` | 1,529.4 | 878.5 | `N/A` | `N/A` | 4 mẫu patch 2026-11-28 (`claude_13_patch_meta`) |
| Claude | `D50` | 2026-11-26 | `anthropic_batch` | `32768` | `omitted` | `adaptive (effort=low)` | 2,672.5 | 7,756.9 | `N/A` | `~$2.4323` *(chung D50+D100)* | Chạy qua `d50_d100_replace_meta` |
| Claude | `D100` | 2026-11-26 | `anthropic_batch` | `32768` | `omitted` | `adaptive (effort=low)` | 2,545.5 | 10,657.7 | `N/A` | *(chung D50+D100)* | Chạy qua `d50_d100_replace_meta` |
| Claude | `P1_CoD` | 2026-11-24 / 11-28 | `anthropic` | `16384` | `omitted` | `standard_api (no flag)` | 2,261.4 | 607.9 | `N/A` | `N/A` | 5 mẫu patch 2026-11-28 |
| Claude | `P2_FactCore` | 2026-11-24 | `anthropic` | `16384` | `omitted` | `standard_api (no flag)` | 2,751.4 | 3,270.8 | `N/A` | `N/A` | Output token cao dù không truyền cờ |
| Claude | `P3_LostInMiddle` | 2026-11-24 / 11-28 | `anthropic` | `16384` | `omitted` | `standard_api (no flag)` | 2,875.4 | 2,632.2 | `N/A` | `N/A` | 4 mẫu patch 2026-11-28 |
| Claude | `S1` | 2026-11-24 | `anthropic_batch` | `32768` | `omitted` | `default_adaptive` | 2,425.4 | 10,097.6 | `N/A` | *(chung nhóm SLO5: `$5.5758`)* | Batch `prompts_group_slo5.json` |
| Claude | `S2` | 2026-11-24 | `anthropic_batch` | `32768` | `omitted` | `default_adaptive` | 2,481.4 | 9,501.6 | `N/A` | *(chung nhóm SLO5)* | Batch `prompts_group_slo5.json` |
| Claude | `O1` | 2026-11-24 | `anthropic_batch` | `32768` | `omitted` | `default_adaptive` | 2,129.4 | 10,027.4 | `N/A` | *(chung nhóm SLO5)* | Batch `prompts_group_slo5.json` |
| Claude | `O2` | 2026-11-24 | `anthropic_batch` | `32768` | `omitted` | `default_adaptive` | 2,164.4 | 8,915.9 | `N/A` | *(chung nhóm SLO5)* | Batch `prompts_group_slo5.json` |
| Claude | `L50` | 2026-11-24 | `anthropic_batch` | `32768` | `omitted` | `default_adaptive` | 2,223.4 | 4,087.5 | `N/A` | *(chung nhóm SLO5)* | Batch `prompts_group_slo5.json` |
| Claude | `L150` | 2026-11-24 | `anthropic_batch` | `32768` | `omitted` | `default_adaptive` | 2,223.4 | 3,675.9 | `N/A` | `$0.5125` *(batch est)* | Batch `prompts_l150.json` |
| DeepSeek | `Baseline` | 2026-11-25 / 11-27 | `openrouter` (`DeepInfra` 352) | `16384` | `0.0` | `reasoning: enabled=true` | 1,175.7 | 1,644.0 | 1,039.0 (500/500) | `$0.3680` | 352 mẫu (guid 149..501) patch 2026-11-27 |
| DeepSeek | `D50` | 2026-11-27 | `openrouter` (`DeepInfra` 500) | `16384` | `0.0` | `reasoning: effort=low` | 2,017.7 | 7,071.2 | 6,775.2 (500/500) | `$1.2645` | `d50_d100_replace_meta` |
| DeepSeek | `D100` | 2026-11-27 | `openrouter` (`DeepInfra` 500) | `16384` | `0.0` | `reasoning: effort=low` | 1,928.7 | 8,194.1 | 7,874.4 (500/500) | `$1.4362` | `d50_d100_replace_meta` |
| DeepSeek | `P1_CoD` | 2026-11-25 | `openrouter` | `16384` | `0.0` | `reasoning: enabled=true` | 1,697.7 | 3,733.1 | 3,483.7 (500/500) | `$0.7391` | `new_run_meta` |
| DeepSeek | `P2_FactCore` | 2026-11-25 | `openrouter` | `16384` | `0.0` | `reasoning: enabled=true` | 2,034.7 | 4,445.7 | 4,194.4 (500/500) | `$0.8661` | `new_run_meta` |
| DeepSeek | `P3_LostInMiddle` | 2026-11-25 | `openrouter` | `16384` | `0.0` | `reasoning: enabled=true` | 2,140.7 | 4,768.0 | 4,507.9 (500/500) | `$0.9228` | `new_run_meta` |
| DeepSeek | `S1` | **2026-12-08** | `openrouter` (`DeepInfra` 500) | `16384` | `0.0` | `reasoning: effort=low` | 1,825.7 | 6,388.5 | 6,114.1 (500/500) | `$1.1336` | `slo_replace_meta` |
| DeepSeek | `S2` | **2026-12-08** | `openrouter` (`DeepInfra` 500) | `16384` | `0.0` | `reasoning: effort=low` | 1,874.7 | 6,457.7 | 6,184.1 (500/500) | `$1.1405` | `slo_replace_meta` |
| DeepSeek | `O1` | **2026-12-08** | `openrouter` (`DeepInfra` 500) | `16384` | `0.0` | `reasoning: effort=low` | 1,615.7 | 6,782.7 | 6,502.9 (500/500) | `$1.1948` | `slo_replace_meta` |
| DeepSeek | `O2` | **2026-12-08** | `openrouter` (`DeepInfra` 500) | `16384` | `0.0` | `reasoning: effort=low` | 1,633.7 | 6,744.8 | 6,467.0 (500/500) | `$1.1890` | `slo_replace_meta` |
| DeepSeek | `L50` | 2026-10-10..11 | `deepseek` | `4096` | `unlogged` (`stream=true`) | `reasoning: enabled=false` | 1,688.6 | 103.0 | 0.0 (0/500) | `$0.0681` | Giữ từ đợt cũ 10/10 |
| DeepSeek | `L150` | 2026-10-10..11 | `deepseek` | `4096` | `unlogged` (`stream=true`) | `reasoning: enabled=false` | 1,688.6 | 386.3 | 0.0 (0/500) | `$0.0944` | Giữ từ đợt cũ 10/10 |
| ChatGPT | `Baseline` | 2026-11-27 | `openrouter` | `16384` | `0.0` | `default_model_reasoning` | 809.6 | 238.0 | 35.9 (408/500) | `$0.1034` | guid 205, 493 retry ở temp=0.0 |
| ChatGPT | `D50` | 2026-11-27 | `openrouter` (`OpenAI` 500) | `16384` | `0.0` | `reasoning: effort=low` | 1,414.8 | 1,031.8 | 831.4 (500/500) | `$0.3452` | `d50_d100_replace_meta` |
| ChatGPT | `D100` | 2026-11-27 | `openrouter` (`OpenAI` 500) | `16384` | `0.0` | `reasoning: effort=low` | 1,347.8 | 1,050.2 | 829.8 (500/500) | `$0.3444` | `d50_d100_replace_meta` |
| ChatGPT | `P1_CoD` | 2026-11-27 | `openrouter` | `16384` | `0.0` | `default_model_reasoning` | 1,213.6 | 287.2 | 116.2 (434/500) | `$0.1437` | `new_run_meta` |
| ChatGPT | `P2_FactCore` | 2026-11-27 | `openrouter` | `16384` | `0.0` *(guid 363: `0.1`)* | `default_model_reasoning` | 1,457.6 | 248.2 | 94.9 (376/500) | `$0.1528` | guid 363 retry ở temp=0.1 |
| ChatGPT | `P3_LostInMiddle` | 2026-11-27 | `openrouter` | `16384` | `0.0` | `default_model_reasoning` | 1,559.6 | 343.2 | 183.3 (490/500) | `$0.1832` | `new_run_meta` |
| ChatGPT | `S1` | 2026-10-10..11 | `openai` / `openrouter` | `unlogged` / `4096` / `16384` | `unlogged` | `default_model_reasoning` | 1,269.4 | 3,042.8 | 2,849.7 (500/500) | `N/A` *(OpenRouter: `$0.0077`)* | guid 501 patch sau |
| ChatGPT | `S2` | 2026-10-10..11 | `openai` / `openrouter` | `unlogged` / `4096` / `16384` | `unlogged` | `default_model_reasoning` | 1,308.5 | 2,507.8 | 2,323.1 (500/500) | `N/A` *(OpenRouter: `$0.0082`)* | 494 `openai`, 6 `openrouter` |
| ChatGPT | `O1` | 2026-10-10..11 | `openai` / `openrouter` | `unlogged` / `4096` | `unlogged` | `default_model_reasoning` | 1,134.4 | 3,427.0 | 3,229.0 (500/500) | `N/A` *(OpenRouter: `$0.0099`)* | guid 499 patch sau |
| ChatGPT | `O2` | 2026-10-10..11 | `openai` / `openrouter` | `unlogged` / `4096` | `unlogged` | `default_model_reasoning` | 1,147.5 | 2,817.2 | 2,625.3 (500/500) | `N/A` *(OpenRouter: `$0.0098`)* | 493 `openai`, 7 `openrouter` |
| ChatGPT | `L50` | 2026-10-10..11 | `openai` / `openrouter` | `unlogged` / `4096` / `16384` | `unlogged` | `default_model_reasoning` | 1,178.5 | 879.4 | 787.9 (500/500) | `N/A` *(OpenRouter: `$0.0046`)* | 493 `openai`, 7 `openrouter` |
| ChatGPT | `L150` | 2026-10-10..11 | `openai` / `openrouter` | `unlogged` / `4096` / `16384` | `unlogged` | `default_model_reasoning` | 1,178.5 | 289.0 | 91.5 (500/500) | `N/A` *(OpenRouter: `$0.0022`)* | 493 `openai`, 7 `openrouter` |
