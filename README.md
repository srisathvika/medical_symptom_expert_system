
# 🩺 Medical Symptom Expert System

An educational AI application that analyses fictional symptom descriptions using Machine Learning and a multi-stage agent workflow. Built with **Python, LangGraph, Streamlit, Hugging Face and Scikit-learn**.

The system processes symptom text, performs a basic safety keyword check, and uses a Random Forest classifier to predict one of six predefined dataset categories.

> ⚠️ **Disclaimer:** This is an educational prototype, not a medical diagnosis or treatment tool. It uses synthetic data and must not be used for real medical decisions. Always seek advice from a qualified healthcare professional.

## ✨ Features

- **Multi-agent workflow:** Coordinates different processing stages using LangGraph.
- **Symptom analysis:** Accepts free-text symptom descriptions.
- **Safety screening:** Checks for predefined warning phrases before classification.
- **Machine Learning classification:** Predicts one of six categories using TF-IDF and Random Forest.
- **Conditional routing:** Bypasses the classifier when a configured warning phrase is detected.
- **Dataset streaming:** Streams synthetic symptom data from Hugging Face.
- **Interactive dashboard:** Displays workflow execution, predictions, model metrics and feature importance.
- **Model evaluation:** Provides accuracy, precision, recall, F1-score and a confusion matrix.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Streamlit User Interface] --> B[LangGraph Workflow]
    B --> C[Planning Agent]
    C --> D[Safety Screening]
    D --> E{Warning Phrase Detected?}
    E -->|Yes| G[Execution Agent]
    E -->|No| F[TF-IDF + Random Forest]
    F --> G
    G --> H[Educational Output]
```

### Workflow Components

| Component | Responsibility |
|---|---|
| Planning Agent | Validates and structures the symptom input. |
| Safety Screening | Checks the input against a predefined list of warning phrases. |
| Random Forest Classifier | Predicts a category from the symptom text. |
| Execution Agent | Generates a cautious response and indicates when human review is required. |
| LangGraph | Manages shared state, workflow execution and conditional routing. |

The system follows two execution paths:

**Normal route:**
Planning → Safety Screening → Random Forest Classification → Execution

**Safety override route:**
Planning → Safety Screening → Execution

When a configured warning phrase is detected, the classification stage is skipped.

## 🧠 Machine Learning

The application uses a Scikit-learn Pipeline combining TF-IDF text vectorisation and Random Forest classification.

**Text preprocessing and feature extraction**
- TF-IDF Vectorizer
- Unigrams and bigrams
- Maximum features: 5,000
- English stop-word removal
- Minimum document frequency: 2

**Random Forest configuration**
- Number of estimators: 200
- Class weights: Balanced
- Random state: 42
- Parallel processing enabled

### Predicted Categories

The model predicts one of six dataset categories:

1. Dengue
2. Diarrhea
3. Influenza
4. Measles
5. Pneumonia
6. Typhoid

## 📊 Dataset and Model Performance

**Dataset:** [Clinical Symptom2Disease English Dataset](https://huggingface.co/datasets/notlath/eng_dataset)

The dataset contains synthetic English symptom narratives with six predefined labels. Data is accessed using Hugging Face streaming.

### Dataset Distribution

| Partition | Records |
|---|---:|
| Training | 1,470 |
| Validation | 315 |
| Testing | 315 |
| **Total** | **2,100** |

### Classification Results

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 98.4% |
| Macro Precision | 98.4% |
| Macro Recall | 98.4% |
| Macro F1-score | 98.4% |

These results apply to the synthetic dataset and its particular train/test split. Similar narratives may occur across partitions, so the scores should not be interpreted as evidence of clinical accuracy or real-world generalisation.

## 🖥️ Application Interface

The Streamlit application provides three main sections:

**1. Symptom Assessment**
- Enter a fictional symptom description.
- Provide optional age and duration.
- View the Planning Agent output.
- Inspect safety screening and classification results.
- Follow the LangGraph execution trace.

**2. Dataset & Model Evaluation**
- View streamed dataset statistics.
- Explore training and testing distributions.
- Examine classification metrics.
- Inspect the confusion matrix and feature importance.

**3. Knowledge Base & Limitations**
- Understand the model's capabilities.
- Review dataset limitations.
- Explore the safety and responsible-use information.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangGraph | Agent workflow orchestration |
| Streamlit | Interactive user interface |
| Hugging Face Datasets | Dataset streaming |
| Scikit-learn | Machine Learning pipeline |
| TF-IDF | Text feature extraction |
| Random Forest | Multi-class classification |
| Pandas | Data processing |
| NumPy | Numerical operations |

## 🚀 Installation and Setup

### Prerequisites

- Python 3.12
- Internet connection for Hugging Face dataset streaming

### 1. Clone the repository

```bash
git clone https://github.com/srisathvika/medical_symptom_expert_system.git

cd medical_symptom_expert_system
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the environment

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## 🔒 Safety and Responsible Use

- The application is intended strictly for educational and demonstration purposes.
- The dataset contains synthetic symptom narratives.
- Do not enter real patient information or personally identifiable health data.
- The warning-phrase screening component is not a validated emergency detection system.
- A missing warning phrase does not establish that a person is safe.
- Model scores are not clinical probabilities.
- The application does not diagnose conditions, recommend treatment, prescribe medication or contact healthcare services.

## 🔮 Future Improvements

- Experiment with transformer-based text classification.
- Improve text preprocessing and model generalisation.
- Introduce similarity-aware dataset splitting.
- Expand automated testing and workflow monitoring.
- Improve confidence calibration and prediction interpretation.
- Enhance the user interface and workflow visualisation.

## 👩‍💻 Author

**Sri Sathvika Mudari**

MSc Artificial Intelligence  
University of East London

[GitHub](https://github.com/srisathvika) | [LinkedIn](https://linkedin.com/in/srisathvika-mudari)

---

⭐ If you find this project interesting, feel free to explore the repository!
