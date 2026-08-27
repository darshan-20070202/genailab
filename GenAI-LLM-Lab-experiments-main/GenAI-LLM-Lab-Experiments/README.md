# CS4V48 Generative AI & Large Language Models (GenAI & LLM) Laboratory

Comprehensive laboratory repository for **CS4V48 - GenAI & LLM Lab**, containing all 12 experiments organized with 5 dedicated parameters per experiment.

---

## Repository Structure

```text
GenAI-LLM-Lab-Experiments/
├── README.md
├── Experiment_01_Text_Generation_Foundation_Models/
│   ├── 1_Aim.md
│   ├── 2_Algorithm_Procedure.md
│   ├── 3_Pseudocode.md
│   ├── 4_Program_Code.py
│   └── 5_Result_Output.md
├── Experiment_02_Prompt_Engineering_Techniques/
│   ├── 1_Aim.md
│   ├── 2_Algorithm_Procedure.md
│   ├── 3_Pseudocode.md
│   ├── 4_Program_Code.py
│   └── 5_Result_Output.md
├── Experiment_03_Conversational_AI_Chatbot/
│   ├── 1_Aim.md
│   ├── 2_Algorithm_Procedure.md
│   ├── 3_Pseudocode.md
│   ├── 4_Program_Code.py
│   └── 5_Result_Output.md
├── Experiment_04_Text_Summarization_and_QA/
│   ├── 1_Aim.md
│   ├── 2_Algorithm_Procedure.md
│   ├── 3_Pseudocode.md
│   ├── 4_Program_Code.py
│   └── 5_Result_Output.md
├── Experiment_05_Sentiment_and_ZeroShot_Classification/
│   ├── 1_Aim.md
│   ├── 2_Algorithm_Procedure.md
│   ├── 3_Pseudocode.md
│   ├── 4_Program_Code.py
│   └── 5_Result_Output.md
├── Experiment_06_RAG_System_Using_FAISS/
│   ├── 1_Aim.md
│   ├── 2_Algorithm_Procedure.md
│   ├── 3_Pseudocode.md
│   ├── 4_Program_Code.py
│   └── 5_Result_Output.md
├── Experiment_07_Code_Generation_and_Debugging/
│   ├── 1_Aim.md
│   ├── 2_Algorithm_Procedure.md
│   ├── 3_Pseudocode.md
│   ├── 4_Program_Code.py
│   └── 5_Result_Output.md
├── Experiment_08_Image_Generation_Diffusion_Models/
│   ├── 1_Aim.md
│   ├── 2_Algorithm_Procedure.md
│   ├── 3_Pseudocode.md
│   ├── 4_Program_Code.py
│   └── 5_Result_Output.md
├── Experiment_09_Multimodal_AI_Vision_Language/
│   ├── 1_Aim.md
│   ├── 2_Algorithm_Procedure.md
│   ├── 3_Pseudocode.md
│   ├── 4_Program_Code.py
│   └── 5_Result_Output.md
├── Experiment_10_FineTuning_Language_Model/
│   ├── 1_Aim.md
│   ├── 2_Algorithm_Procedure.md
│   ├── 3_Pseudocode.md
│   ├── 4_Program_Code.py
│   └── 5_Result_Output.md
├── Experiment_11_Multimedia_Content_Generation/
│   ├── 1_Aim.md
│   ├── 2_Algorithm_Procedure.md
│   ├── 3_Pseudocode.md
│   ├── 4_Program_Code.py
│   └── 5_Result_Output.md
└── Experiment_12_Deployment_and_ROUGE_Evaluation/
    ├── 1_Aim.md
    ├── 2_Algorithm_Procedure.md
    ├── 3_Pseudocode.md
    ├── 4_Program_Code.py
    └── 5_Result_Output.md
```

---

## Experiment List

| Ex No. | Experiment Title | Key Foundation Models / Libraries |
|---|---|---|
| **01** | Text Generation Using Pre-Trained Foundation Models | `gpt2`, Hugging Face `transformers` |
| **02** | Prompt Engineering (Zero-shot, Few-shot, CoT) | `gpt2`, In-Context Learning |
| **03** | Conversational AI Chatbot | `microsoft/DialoGPT-medium`, `torch` |
| **04** | Text Summarization & Question-Answering | `facebook/bart-large-cnn`, `distilbert-squad` |
| **05** | Sentiment Analysis & Zero-Shot Classification | `sst-2`, `facebook/bart-large-mnli` |
| **06** | Retrieval-Augmented Generation (RAG) | `all-MiniLM-L6-v2`, `faiss`, `flan-t5-base` |
| **07** | AI Code Generation & Debugging Assistant | `Salesforce/codegen-350M-mono` |
| **08** | Image Generation Using Diffusion Models | `runwayml/stable-diffusion-v1-5`, `diffusers` |
| **09** | Multimodal AI (Captioning & VQA) | `Salesforce/blip-image-captioning`, `blip-vqa` |
| **10** | Fine-Tuning a Pre-Trained Model on Domain Data | `distilbert-base-uncased`, IMDb, `Trainer` |
| **11** | Multimedia Content Generation System | FLAN-T5 (Text) + Stable Diffusion (Img) + gTTS (Audio) |
| **12** | Deployment & ROUGE Output Evaluation | `gradio`, `evaluate`, `rouge_score` |

---

## Setup & Execution

### 1. Install Dependencies
```bash
pip install torch transformers diffusers sentence-transformers faiss-cpu datasets evaluate rouge_score gradio gtts pillow accelerate
```

### 2. Run Any Experiment
```bash
cd Experiment_01_Text_Generation_Foundation_Models
python3 4_Program_Code.py
```
