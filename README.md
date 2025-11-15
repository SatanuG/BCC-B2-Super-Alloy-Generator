<p align="center">
  <img src="assets\project_logo.png" alt="Project Logo" width="65%">
</p>

<h1 align="center">Physics-Assisted Alloy Design Alloy Framework</h1>

<p align="center">
  A modular framework for physics-guided generative modeling of BCC/B2 superalloys.
</p>


#### Paper Link: https://openreview.net/pdf?id=24lzMGlvnq

A framework for optimizing and generating **BCC/B2 superalloy compositions** using **large language models (LLMs)**, with physics-based simulations.

This repository contains tools for:
- Composition generation (SFT, DPO, RL, Agentic Models)
- Thermocalc-based reward computation
- Dataset creation utilities
- Evaluation metrics (diversity, fidelity, SMACT validity)
- Baseline comparison against API models and crystal generators (which is a superset of alloy generation task)

---

## Data

SFT training data: individual BCC and B2 are in 'data' directory. These are expert curated from Materials Project data.

DPO training data: We cannot provide the data Thermo-Calc is a licensed software.


## 📁 Repository Structure

```
C:.
|   license.txt
|   project.toml
|   README.md
|   setup.py
|   __init__.py
|
+---data
|       b2_compositions.csv
|       bcc_compositions.csv
|
+---eval
|       conversion_utilities.py
|       element_diversity.py
|       evaluation_diversity.py
|       evaluation_validity.py
|       eval_util.py
|       fetch_alloys_mp20.py
|       load_data.py
|       preprocess_baseline_cifs.py
|       reward_comparison.py
|       __init__.py
|
\---src
        agentic_baseline.py
        api_model_generation.py
        dpo_dataset_creator.py
        dpo_training.py
        gemini_dspy.py
        prompts.py
        reward_function.py
        sft.py
        sft_dataset_creator.py
        tc.py
        __init__.py
---

# 🔧 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/SatanuG/BCC-B2-Super-Alloy-Generator.git
cd BCC-B2-Alloy-Generator
```

### 2. Create a Conda Environment (recommended)
```bash
conda create -n alloy python=3.10 -y
conda activate alloy
```

### 3. Install Requirements
```bash
pip install -r requirements.txt
```

### 4. Install as a Package
```bash
pip install -e .
```


# 🚀 Running Key Scripts


### Train SFT model
```bash
accelerate launch sft.py --model_name allenai/OLMo-2-1124-7B-Instruct --run_name olmo_v1.0_sft
```

### Train DPO model
```bash
accelerate launch dpo_training.py --model_name meta-llama/Llama-3.1-8B-Instruct --run_name llama_preference_tuning --adapter_path <path to the SFT adapter> --dataset_path <path to the dpo training data>
```


### Generate Samples from Trained Model
```bash
python launch sample.py --model_name allenai/OLMo-2-1124-7B-Instruct --model_path <path to the model adapter> --generation_task pair --num_samples 1000 --batch_size 10 --output <path to the output of the model>
```


---

# 📄 Citation

If you use this repository in your research:

```
@inproceedings{ghosh2025preference,
  title        = {Preference Learning from Physics-Based Feedback: Tuning Language Models to Design {BCC/B2} Superalloys},
  author       = {Ghosh, Satanu and Holgate, Collin and Brodnik, Neal R. and Downey, Doug and Daly, Samantha and Pollock, Tresa and Carton, Samuel},
  booktitle    = {NeurIPS AI4Mat Workshop},
  year         = {2025},
  url          = {https://openreview.net/forum?id=24lzMGlvnq},
  note         = {OpenReview preprint}
}

```

---

# 📬 Contact

**Satanu Ghosh**  
PhD Candidate, University of New Hampshire  
Website: https://satanug.github.io\
Email: satanu.ghosh[at]unh.edu