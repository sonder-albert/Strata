# int4 quantizer-variant comparison (trunk Q8_ROW attention)

SNR dB round-trip vs production Q8_ROW decode (higher = better).

| variant | min | p10 | median | max |
|---|---|---|---|---|
| a_asym_minmax_g64 | 19.14 | 19.87 | 20.62 | 20.89 |
| b_sym_max_g64 | 16.13 | 17.22 | 18.85 | 19.27 |
| c_asym_clip999_g64 | 19.22 | 19.96 | 20.7 | 20.97 |
| d_asym_minmax_g32 | 21.08 | 21.52 | 21.91 | 22.09 |
| e_asym_minmax_g16 | 23.22 | 23.43 | 23.61 | 23.71 |

## per-tensor (sorted by baseline a)

| tensor | a_asym_minmax_g64 | b_sym_max_g64 | c_asym_clip999_g64 | d_asym_minmax_g32 | e_asym_minmax_g16 |
|---|---|---|---|---|---|
| model.llm.layers.12.attn.wr_du.weight | 19.14 | 16.13 | 19.22 | 21.08 | 23.22 |
| model.llm.layers.10.attn.wr_du.weight | 19.33 | 16.35 | 19.42 | 21.19 | 23.26 |
| model.llm.layers.9.attn.wr_du.weight | 19.33 | 16.29 | 19.41 | 21.21 | 23.28 |
| model.llm.layers.14.attn.wr_du.weight | 19.4 | 16.43 | 19.48 | 21.26 | 23.32 |
| model.llm.layers.18.attn.wr_du.weight | 19.4 | 16.36 | 19.48 | 21.25 | 23.3 |
| model.llm.layers.13.attn.wr_du.weight | 19.44 | 16.54 | 19.52 | 21.28 | 23.31 |
| model.llm.layers.15.attn.wr_du.weight | 19.45 | 16.5 | 19.54 | 21.28 | 23.32 |
| model.llm.layers.21.attn.wr_du.weight | 19.47 | 16.53 | 19.56 | 21.28 | 23.32 |
| model.llm.layers.20.attn.wr_du.weight | 19.51 | 16.56 | 19.59 | 21.29 | 23.33 |
| model.llm.layers.16.attn.wr_du.weight | 19.53 | 16.62 | 19.62 | 21.32 | 23.35 |
| model.llm.layers.19.attn.wr_du.weight | 19.55 | 16.75 | 19.64 | 21.33 | 23.34 |
| model.llm.layers.8.attn.wr_du.weight | 19.63 | 16.84 | 19.71 | 21.38 | 23.37 |
| model.llm.layers.22.attn.wr_du.weight | 19.75 | 16.98 | 19.84 | 21.43 | 23.41 |
| model.llm.layers.7.attn.wr_du.weight | 19.87 | 17.22 | 19.96 | 21.52 | 23.43 |
| model.llm.layers.6.attn.wr_du.weight | 19.88 | 17.35 | 19.98 | 21.52 | 23.43 |
| model.llm.layers.1.attn.wr_du.weight | 20.05 | 17.81 | 20.15 | 21.58 | 23.45 |
| model.llm.layers.4.attn.wr_du.weight | 20.07 | 17.78 | 20.17 | 21.6 | 23.46 |
| model.llm.layers.2.attn.wr_du.weight | 20.11 | 17.84 | 20.2 | 21.63 | 23.48 |
| model.llm.layers.3.attn.wr_du.weight | 20.16 | 17.97 | 20.26 | 21.66 | 23.49 |
| model.llm.layers.18.attn.wk_dv.weight | 20.17 | 17.98 | 20.26 | 21.67 | 23.5 |
| model.llm.layers.22.attn.wk_dv.weight | 20.21 | 18.1 | 20.3 | 21.67 | 23.49 |
| model.llm.layers.21.attn.wk_dv.weight | 20.22 | 18.07 | 20.31 | 21.7 | 23.51 |
| model.llm.layers.16.attn.wv_dv.weight | 20.28 | 18.34 | 20.37 | 21.69 | 23.47 |
| model.llm.layers.23.attn.wq_du.weight | 20.29 | 18.41 | 20.39 | 21.68 | 23.47 |
| model.llm.layers.4.attn.wv_dv.weight | 20.31 | 18.45 | 20.4 | 21.69 | 23.47 |
| model.llm.layers.20.attn.wk_dv.weight | 20.33 | 18.29 | 20.42 | 21.76 | 23.54 |
| model.llm.layers.10.attn.wv_dv.weight | 20.36 | 18.42 | 20.44 | 21.74 | 23.51 |
| model.llm.layers.19.attn.wk_dv.weight | 20.39 | 18.4 | 20.48 | 21.79 | 23.55 |
| model.llm.layers.19.attn.wv_dv.weight | 20.4 | 18.65 | 20.48 | 21.72 | 23.46 |
| model.llm.layers.2.attn.wv_dv.weight | 20.42 | 18.62 | 20.51 | 21.75 | 23.51 |
| model.llm.layers.14.attn.wk_dv.weight | 20.43 | 18.47 | 20.52 | 21.82 | 23.57 |
| model.llm.layers.22.attn.wv_dv.weight | 20.43 | 18.68 | 20.51 | 21.75 | 23.49 |
| model.llm.layers.15.attn.wv_dv.weight | 20.44 | 18.59 | 20.53 | 21.79 | 23.54 |
| model.llm.layers.3.attn.wv_dv.weight | 20.44 | 18.6 | 20.53 | 21.79 | 23.54 |
| model.llm.layers.16.attn.wo_ud.weight | 20.49 | 18.71 | 20.58 | 21.82 | 23.56 |
| model.llm.layers.2.attn.wo_ud.weight | 20.49 | 18.69 | 20.58 | 21.82 | 23.56 |
| model.llm.layers.7.attn.wv_dv.weight | 20.49 | 18.68 | 20.57 | 21.82 | 23.54 |
| model.llm.layers.21.attn.wv_dv.weight | 20.5 | 18.73 | 20.58 | 21.82 | 23.54 |
| model.llm.layers.1.attn.wv_dv.weight | 20.51 | 18.74 | 20.59 | 21.82 | 23.54 |
| model.llm.layers.21.attn.wo_ud.weight | 20.51 | 18.75 | 20.59 | 21.82 | 23.55 |
| model.llm.layers.18.attn.wv_dv.weight | 20.52 | 18.8 | 20.61 | 21.81 | 23.53 |
| model.llm.layers.21.attn.wq_du.weight | 20.52 | 18.63 | 20.61 | 21.87 | 23.6 |
| model.llm.layers.12.attn.wk_dv.weight | 20.53 | 18.7 | 20.62 | 21.87 | 23.59 |
| model.llm.layers.2.attn.gate_attn.weight | 20.53 | 18.73 | 20.62 | 21.86 | 23.57 |
| model.llm.layers.22.attn.wq_du.weight | 20.53 | 18.67 | 20.62 | 21.87 | 23.6 |
| model.llm.layers.1.attn.wo_ud.weight | 20.54 | 18.76 | 20.63 | 21.86 | 23.58 |
| model.llm.layers.13.attn.wk_dv.weight | 20.54 | 18.64 | 20.63 | 21.89 | 23.62 |
| model.llm.layers.18.attn.wq_du.weight | 20.54 | 18.64 | 20.63 | 21.88 | 23.6 |
| model.llm.layers.5.attn.wo_ud.weight | 20.54 | 18.78 | 20.63 | 21.86 | 23.57 |
| model.llm.layers.7.attn.wk_dv.weight | 20.56 | 18.72 | 20.65 | 21.89 | 23.61 |
| model.llm.layers.9.attn.wv_dv.weight | 20.56 | 18.84 | 20.65 | 21.85 | 23.56 |
| model.llm.layers.15.attn.wk_dv.weight | 20.57 | 18.7 | 20.66 | 21.91 | 23.61 |
| model.llm.layers.6.attn.wv_dv.weight | 20.57 | 18.79 | 20.66 | 21.89 | 23.59 |
| model.llm.layers.20.attn.wv_dv.weight | 20.58 | 18.87 | 20.67 | 21.86 | 23.56 |
| model.llm.layers.22.attn.wo_ud.weight | 20.58 | 18.8 | 20.66 | 21.89 | 23.59 |
| model.llm.layers.3.attn.wo_ud.weight | 20.58 | 18.8 | 20.66 | 21.88 | 23.58 |
| model.llm.layers.5.attn.gate_attn.weight | 20.58 | 18.8 | 20.67 | 21.88 | 23.59 |
| model.llm.layers.8.attn.wv_dv.weight | 20.58 | 18.82 | 20.66 | 21.86 | 23.57 |
| model.llm.layers.16.attn.gate_attn.weight | 20.59 | 18.82 | 20.68 | 21.89 | 23.59 |
| model.llm.layers.17.attn.wo_ud.weight | 20.59 | 18.84 | 20.68 | 21.89 | 23.6 |
| model.llm.layers.17.attn.wq_du.weight | 20.59 | 18.81 | 20.67 | 21.89 | 23.59 |
| model.llm.layers.3.attn.gate_attn.weight | 20.59 | 18.8 | 20.67 | 21.9 | 23.6 |
| model.llm.layers.13.attn.wv_dv.weight | 20.6 | 18.85 | 20.68 | 21.89 | 23.59 |
| model.llm.layers.14.attn.wv_dv.weight | 20.6 | 18.86 | 20.68 | 21.88 | 23.57 |
| model.llm.layers.4.attn.gate_attn.weight | 20.6 | 18.82 | 20.68 | 21.9 | 23.6 |
| model.llm.layers.10.attn.gate_attn.weight | 20.62 | 18.82 | 20.7 | 21.91 | 23.61 |
| model.llm.layers.12.attn.wv_dv.weight | 20.62 | 18.9 | 20.71 | 21.9 | 23.59 |
| model.llm.layers.16.attn.wk_dv.weight | 20.62 | 18.85 | 20.71 | 21.93 | 23.62 |
| model.llm.layers.20.attn.wq_du.weight | 20.62 | 18.8 | 20.7 | 21.93 | 23.62 |
| model.llm.layers.1.attn.gate_attn.weight | 20.63 | 18.88 | 20.72 | 21.93 | 23.62 |
| model.llm.layers.19.attn.wq_du.weight | 20.63 | 18.83 | 20.72 | 21.93 | 23.63 |
| model.llm.layers.20.attn.wo_ud.weight | 20.63 | 18.91 | 20.72 | 21.92 | 23.61 |
| model.llm.layers.4.attn.wo_ud.weight | 20.63 | 18.91 | 20.72 | 21.92 | 23.61 |
| model.llm.layers.23.attn.gate_attn.weight | 20.64 | 18.94 | 20.72 | 21.91 | 23.61 |
| model.llm.layers.5.attn.wq_du.weight | 20.64 | 18.88 | 20.72 | 21.93 | 23.63 |
| model.llm.layers.6.attn.wk_dv.weight | 20.64 | 18.9 | 20.73 | 21.93 | 23.61 |
| model.llm.layers.17.attn.gate_attn.weight | 20.66 | 18.94 | 20.74 | 21.93 | 23.61 |
| model.llm.layers.9.attn.wk_dv.weight | 20.66 | 18.86 | 20.74 | 21.96 | 23.64 |
| model.llm.layers.16.attn.wq_du.weight | 20.67 | 18.92 | 20.76 | 21.95 | 23.63 |
| model.llm.layers.6.attn.gate_attn.weight | 20.67 | 18.92 | 20.76 | 21.95 | 23.63 |
| model.llm.layers.7.attn.wo_ud.weight | 20.67 | 18.95 | 20.75 | 21.95 | 23.63 |
| model.llm.layers.8.attn.wk_dv.weight | 20.67 | 18.9 | 20.76 | 21.96 | 23.64 |
| model.llm.layers.10.attn.wk_dv.weight | 20.68 | 18.95 | 20.76 | 21.96 | 23.64 |
| model.llm.layers.11.attn.wq_du.weight | 20.68 | 18.97 | 20.77 | 21.95 | 23.63 |
| model.llm.layers.15.attn.wo_ud.weight | 20.68 | 18.96 | 20.76 | 21.96 | 23.64 |
| model.llm.layers.18.attn.wo_ud.weight | 20.68 | 18.98 | 20.76 | 21.94 | 23.62 |
| model.llm.layers.2.attn.wk_dv.weight | 20.68 | 18.95 | 20.77 | 21.96 | 23.64 |
| model.llm.layers.10.attn.wo_ud.weight | 20.69 | 18.98 | 20.78 | 21.96 | 23.65 |
| model.llm.layers.19.attn.gate_attn.weight | 20.7 | 18.98 | 20.78 | 21.97 | 23.64 |
| model.llm.layers.22.attn.gate_attn.weight | 20.7 | 19.0 | 20.78 | 21.96 | 23.63 |
| model.llm.layers.0.attn.wr_du.weight | 20.71 | 18.97 | 20.79 | 21.98 | 23.65 |
| model.llm.layers.0.attn.wo_ud.weight | 20.72 | 19.02 | 20.8 | 21.98 | 23.64 |
| model.llm.layers.0.attn.wv_dv.weight | 20.72 | 19.05 | 20.81 | 21.97 | 23.64 |
| model.llm.layers.11.attn.wo_ud.weight | 20.72 | 19.04 | 20.8 | 21.98 | 23.65 |
| model.llm.layers.14.attn.wq_du.weight | 20.72 | 19.0 | 20.8 | 21.98 | 23.66 |
| model.llm.layers.20.attn.gate_attn.weight | 20.72 | 19.0 | 20.8 | 21.97 | 23.64 |
| model.llm.layers.8.attn.wo_ud.weight | 20.72 | 19.02 | 20.8 | 21.98 | 23.65 |
| model.llm.layers.9.attn.wo_ud.weight | 20.72 | 19.02 | 20.8 | 21.98 | 23.66 |
| model.llm.layers.11.attn.gate_attn.weight | 20.73 | 19.06 | 20.81 | 21.97 | 23.63 |
| model.llm.layers.12.attn.wq_du.weight | 20.73 | 19.03 | 20.81 | 21.99 | 23.65 |
| model.llm.layers.15.attn.gate_attn.weight | 20.73 | 19.05 | 20.82 | 21.98 | 23.64 |
| model.llm.layers.4.attn.wk_dv.weight | 20.73 | 19.0 | 20.81 | 21.99 | 23.66 |
| model.llm.layers.1.attn.wk_dv.weight | 20.74 | 19.05 | 20.82 | 22.0 | 23.65 |
| model.llm.layers.12.attn.gate_attn.weight | 20.74 | 19.06 | 20.83 | 21.98 | 23.65 |
| model.llm.layers.7.attn.gate_attn.weight | 20.74 | 19.06 | 20.82 | 21.99 | 23.65 |
| model.llm.layers.13.attn.wo_ud.weight | 20.75 | 19.06 | 20.83 | 22.0 | 23.66 |
| model.llm.layers.14.attn.gate_attn.weight | 20.75 | 19.08 | 20.83 | 21.99 | 23.64 |
| model.llm.layers.14.attn.wo_ud.weight | 20.75 | 19.05 | 20.83 | 21.99 | 23.65 |
| model.llm.layers.18.attn.gate_attn.weight | 20.75 | 19.08 | 20.83 | 21.99 | 23.66 |
| model.llm.layers.21.attn.gate_attn.weight | 20.75 | 19.08 | 20.83 | 21.99 | 23.65 |
| model.llm.layers.6.attn.wo_ud.weight | 20.75 | 19.06 | 20.83 | 22.0 | 23.66 |
| model.llm.layers.6.attn.wq_du.weight | 20.75 | 19.07 | 20.83 | 22.0 | 23.66 |
| model.llm.layers.8.attn.gate_attn.weight | 20.76 | 19.08 | 20.84 | 22.0 | 23.65 |
| model.llm.layers.9.attn.gate_attn.weight | 20.76 | 19.1 | 20.84 | 22.0 | 23.65 |
| model.llm.layers.10.attn.wq_du.weight | 20.77 | 19.1 | 20.85 | 22.01 | 23.66 |
| model.llm.layers.15.attn.wq_du.weight | 20.78 | 19.08 | 20.86 | 22.02 | 23.67 |
| model.llm.layers.3.attn.wk_dv.weight | 20.78 | 19.09 | 20.86 | 22.02 | 23.67 |
| model.llm.layers.12.attn.wo_ud.weight | 20.79 | 19.12 | 20.87 | 22.02 | 23.68 |
| model.llm.layers.19.attn.wo_ud.weight | 20.79 | 19.12 | 20.87 | 22.02 | 23.67 |
| model.llm.layers.2.attn.wq_du.weight | 20.79 | 19.13 | 20.88 | 22.03 | 23.68 |
| model.llm.layers.13.attn.gate_attn.weight | 20.8 | 19.14 | 20.88 | 22.02 | 23.67 |
| model.llm.layers.7.attn.wq_du.weight | 20.8 | 19.12 | 20.88 | 22.04 | 23.68 |
| model.llm.layers.0.attn.wk_dv.weight | 20.81 | 19.17 | 20.9 | 22.04 | 23.68 |
| model.llm.layers.13.attn.wq_du.weight | 20.81 | 19.13 | 20.89 | 22.04 | 23.69 |
| model.llm.layers.1.attn.wq_du.weight | 20.82 | 19.17 | 20.9 | 22.05 | 23.69 |
| model.llm.layers.4.attn.wq_du.weight | 20.82 | 19.17 | 20.9 | 22.05 | 23.69 |
| model.llm.layers.8.attn.wq_du.weight | 20.82 | 19.15 | 20.9 | 22.05 | 23.69 |
| model.llm.layers.3.attn.wq_du.weight | 20.83 | 19.18 | 20.91 | 22.06 | 23.69 |
| model.llm.layers.9.attn.wq_du.weight | 20.83 | 19.17 | 20.91 | 22.05 | 23.69 |
| model.llm.layers.0.attn.gate_attn.weight | 20.84 | 19.2 | 20.92 | 22.05 | 23.69 |
| model.llm.layers.0.attn.wq_du.weight | 20.87 | 19.26 | 20.95 | 22.08 | 23.7 |
| model.llm.layers.23.attn.wo_ud.weight | 20.89 | 19.27 | 20.97 | 22.09 | 23.71 |
