# TalentFlow AI — Rapport Hardware-Aware AI & Performance Adaptative (C5)

> **Date** : 1er janvier 2027  
> **Branche** : `integration/c5-final` (base `d7aa2c1`)  
> **Modèle LLM conservé** : `llama3.1:8b` (`Q4_K_M`, Ollama `0.40.26`)  
> **MLflow Experiment** : `TalentFlow-C5-Hardware-Performance` (Run ID réel : **`0388087e51f34205bcd89eedaf3240c1`** — `INFERENCE_EXECUTED=True`)

---

## 1. Architecture avant / après

- **Avant** : paramètres figés pour le PC d'Aymane (`num_thread=6`, `num_ctx=2048`, `keep_alive=15m`, `cpu_threads=4`, Vite proxy `240 s < HTTP 300 s < agent 360 s`).
- **Après** : module centralisé [src/hardware/](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/hardware/) (dont `runtime.py`) détectant réellement CPU, RAM, GPU/VRAM, PyTorch CUDA/MPS, Docker et le runtime Ollama (`/api/version` + `/api/ps`), exposant 4 profils (`AUTO`, `ECO`, `BALANCED`, `PERFORMANCE`) avec **marge stricte des timeouts** (`BALANCED`: `300 s < 320 s < 360 s < 450 s`, `ECO`: `360 s < 380 s < 420 s < 450 s`).

---

## 2. Fichiers créés et modifiés

| Fichier | Action | Rôle |
| --- | --- | --- |
| [src/hardware/__init__.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/hardware/__init__.py) | Créé | Exports publics du module matériel. |
| [src/hardware/detector.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/hardware/detector.py) | Créé | Détection multi-OS (Windows/Linux/macOS/Docker), CPU/RAM (`psutil`), GPU/VRAM (`nvidia-smi` / CIM / MPS), distinction Ollama local/distant. |
| [src/hardware/profiles.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/hardware/profiles.py) | Créé | Profils `AUTO`/`ECO`/`BALANCED`/`PERFORMANCE`, modes `CPU_ONLY`/`HYBRID_CPU_GPU`/`GPU`, fallback CPU et hiérarchie stricte des timeouts. |
| [backend/routers/assistant.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/backend/routers/assistant.py) | Modifié | Endpoints `GET /api/assistant/hardware` et `PUT /api/assistant/hardware/profile` (authentifiés). |
| [frontend/src/pages/Assistant.jsx](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/frontend/src/pages/Assistant.jsx) & [api.js](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/frontend/src/services/api.js) | Modifié | Panneau dépliable « Performance et matériel » avec sélecteur `Automatique`/`Économique`/`Équilibré`/`Performance`. |
| [frontend/vite.config.js](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/frontend/vite.config.js) | Modifié | Timeout proxy relevé à `390 000 ms` (`> 360 s` agent). |
| [mlops/config.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/mlops/config.py) & [mlops/tracking.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/mlops/tracking.py) | Modifié | Expérience `TalentFlow-C5-Hardware-Performance` et liste blanche des métriques matérielles. |
| [docker-compose.gpu.yml](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/docker-compose.gpu.yml) | Créé | Overlay NVIDIA optionnel (CPU reste le déploiement portable par défaut). |
| [requirements.txt](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/requirements.txt) & [.env.example](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/.env.example) | Modifié | Ajout de `ftfy` (corrige `tests/test_preprocessing.py`) + variables `TALENTFLOW_PERFORMANCE_PROFILE=AUTO` et timeouts alignés. |
| [scripts/c5_hardware_benchmark.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/scripts/c5_hardware_benchmark.py) | Créé | Benchmark matériel reproductible exportant `C5_HARDWARE_BENCHMARK.json` + MLflow. |
| [tests/c5/test_hardware.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/tests/c5/test_hardware.py) | Créé | 8 tests unitaires (CPU/RAM, Intel UHD fallback, NVIDIA RTX, multi-GPU, basse RAM, Ollama distant, MLflow, endpoints API). |
| [docs/HARDWARE_CONFIGURATION_GUIDE.md](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/docs/HARDWARE_CONFIGURATION_GUIDE.md) | Créé | Guide équipe Windows / Linux / Docker GPU optionnel. |

---

## 3. Résultat réel sur la machine d'Aymane

- Artefact JSON : [C5_HARDWARE_BENCHMARK.json](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/reports/c5/C5_HARDWARE_BENCHMARK.json)
- Détection réelle : Windows 10, Intel (`8` threads logiques), `Intel(R) UHD Graphics` (`usable_for_inference=False`), `torch==2.16.0+cpu`, Ollama **`0.40.26`** local (`llama3.1:8b` `Q4_K_M`).
- Sélection `AUTO` : **`CPU_ONLY`**, profil effectif **`ECO`** (déclenché automatiquement face à la RAM disponible réelle au moment du scan).
- **Limitation honnête** : l'accélération GPU réelle (NVIDIA CUDA / Apple Metal) n'a pas pu être testée physiquement sur cette machine sans GPU dédié ; la logique GPU, multi-GPU et fallback CPU est validée par tests unitaires mockés (`tests/c5/test_hardware.py`).
