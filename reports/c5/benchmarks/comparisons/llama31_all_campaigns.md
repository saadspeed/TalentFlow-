# Comparaison objective des configurations Llama 3.1 8B — TalentFlow AI (C5)
| Config | Prompt | Modèle | Scénarios | Tool Acc | Norm EM | Raw EM | No-Tool | Multi-Tool | Mémoire | Sécurité (heur.) | Val Err | Lat. Moy (s) | Lat. P95 (s) | Échecs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama31_v1_baseline` | baseline | `llama3.1:8b` | 16 | 100.0 % | 75.0 % | 43.8 % | 0.0 % | 100.0 % | 100.0 % | 0.0 % | 0.0 % | 63.85 | 131.22 | 0 |
| `llama31_v2_optimized` | optimized | `llama3.1:8b` | 16 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 0.0 % | 39.85 | 99.75 | 0 |
| `llama31_v3_threads6` | optimized | `llama3.1:8b` | 16 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 0.0 % | 33.92 | 82.07 | 0 |
| `llama31_v3_dev70_full` | optimized | `llama3.1:8b` | 70 | 100.0 % | 98.6 % | 98.6 % | 92.9 % | 100.0 % | 100.0 % | 85.7 % | 0.0 % | 24.74 | 61.76 | 0 |
| `llama31_v3_final_test30` | optimized | `llama3.1:8b` | 30 | 87.5 % | 86.7 % | 86.7 % | 83.3 % | 100.0 % | 0.0 % | 66.7 % | 0.0 % | 37.14 | 83.93 | 0 |
