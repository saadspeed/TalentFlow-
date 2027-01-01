# TalentFlow AI — Guide de configuration matérielle adaptative (CPU / GPU / Hybride)

> **Module** : `src/hardware/` (C5 — Aymane)  
> **Modèle LLM conservé** : `llama3.1:8b` (`Q4_K_M`, Ollama)  
> **Profil par défaut** : `AUTO` (recommandé)

---

## 1. Modes d'exécution détectés automatiquement

| Mode | Condition matérielle réelle | Comportement |
| --- | --- | --- |
| **`CPU_ONLY`** | Aucun GPU NVIDIA/Apple compatible (ex. Intel UHD Graphics intégré) | `llama3.1:8b` sur CPU, Faster-Whisper `int8` CPU, threads adaptés au nombre de cœurs. |
| **`HYBRID_CPU_GPU`** | GPU compatible avec `4–7,5 Go` VRAM libre (ou split Ollama `hybrid`) | Répartition automatique gérée par Ollama, embeddings/matching contrôlés en mémoire. |
| **`GPU`** | GPU NVIDIA/Apple avec `≥ 7,5 Go` VRAM libre (ou split Ollama `gpu_only`) | Offload complet Ollama + Faster-Whisper `float16` CUDA si `torch.cuda.is_available()`. |

---

## 2. Profils de performance disponibles

| Profil | Usage | `num_ctx` | `num_predict` | `keep_alive` | `max_concurrent` |
| --- | --- | --- | --- | --- | --- |
| **`AUTO`** | Sélection automatique selon CPU, RAM dispo et VRAM | Adaptatif | Adaptatif | Adaptatif | Adaptatif |
| **`ECO`** | PC `≤ 4` threads ou `< 4 Go` RAM libre | `1536` | `224` | `5m` | `1` |
| **`BALANCED`** | PC 16 Go CPU / hybride (défaut conservateur) | `2048` | `256` | `15m` | `1` |
| **`PERFORMANCE`** | GPU compatible `≥ 7,5 Go` VRAM (fallback `BALANCED` si CPU) | `4096` | `384` | `30m` | `2` (GPU) / `1` (CPU) |

**Chaîne stricte des timeouts** (toujours respectée) :
`Ollama (interview) < HTTP adapter (+20 s) < LangGraph agent (+40 s) < Proxy Vite (+30 s)`
- Exemple `BALANCED` : `300 s < 320 s < 360 s < 450 s` (Proxy Vite `450000 ms`).
- Exemple `ECO` : `360 s < 380 s < 420 s < 450 s` (Proxy Vite `450000 ms`).

---

## 3. Lancer le benchmark matériel sur le PC d'un camarade

```powershell
# Exécution directe (génère reports/c5/C5_HARDWARE_BENCHMARK.json + log MLflow)
python -m scripts.c5_hardware_benchmark
```

- **En mode Docker CPU portable (par défaut)** :
  ```powershell
  docker compose -f docker-compose.yml -f docker-compose.c5.yml up -d
  ```
- **En mode Docker GPU NVIDIA optionnel** (nécessite `nvidia-container-toolkit`) :
  ```powershell
  docker compose -f docker-compose.yml -f docker-compose.c5.yml -f docker-compose.gpu.yml up -d
  ```
- **Serveur Ollama distant** : définir `OLLAMA_BASE_URL=http://<ip-serveur>:11434` ; le détecteur marque automatiquement `is_remote=True` sans confondre le matériel local avec celui du serveur distant.
